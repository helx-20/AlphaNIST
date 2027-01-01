"""Report predeclared model selection and failure-mean sampling diagnostics."""
import json,sys,hashlib
from pathlib import Path


def report(root):
    src=root/'cleanFit131.json'
    doc=json.loads(src.read_bytes())
    survey=json.loads((root/'cleanSurvey131.json').read_bytes())
    assert hashlib.sha256(src.read_bytes()).hexdigest()==survey['selection']
    s=doc['summary']
    best=s['best_epoch']
    assert best==min(range(9),key=s['validation_ce'].__getitem__)
    o=s['before']['initial']
    a=s['after']['initial']
    ok=doc['refresh']
    assert ok==(best>0 and a['log_loss']<o['log_loss'])
    n=sum(v['slots'] for v in s['splits'].values())
    assert n==262127 and all(v['slots']*4==v['paths'] for v in s['splits'].values())
    assert survey['split']==s['splits']['held']
    who='采用微调后的关键度网络' if ok else '沿用原关键度网络'
    print('# 用修正仿真设置下的新轨迹微调关键度')
    print()
    print(f"**{who}。** 验证集选中第 {best} 轮。留出初态的三分类交叉熵从 {o['log_loss']:.6f} 到 {a['log_loss']:.6f}，各任务风险最高 1% 的开局中，失败率从 {o['top_rate']:.2%} 到 {a['top_rate']:.2%}。交叉熵越低越好，后一项越高说明同样抽样数能遇到更多失败。")
    print()
    assert all(y['log_loss']<x['log_loss'] for x,y in zip(o['tasks'],a['tasks'],strict=True))
    print(f"五项任务的开局交叉熵都下降，合计相对降幅为 {1.-a['log_loss']/o['log_loss']:.2%}。前 1% 对失败的覆盖率只从 {o['coverage']:.2%} 到 {a['coverage']:.2%}。这次改进主要体现在整体概率预测上，极高风险组找出的失败数变化很小。")
    print()
    print('## 哪些数据参与微调')
    print()
    print(f"从训练库剔除 17 个机械检查反复异常的初态。其余 {n:,} 个初态各独立抽动作跑 4 次，共 {4*n:,} 局。固定 84,000 轮策略，从头执行，最长 350 步。沿用采集时的 0.9 动作限幅。记录开局和局内均匀抽取的一帧，两帧都用本局最终结果作标签。测试五库未参与。")
    print()
    print('| 用途 | 初态 | 局数 | 成功 | 安全失败 | 其中超力 | 纯超时 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for k,label in [('train','拟合'),('validation','选轮'),('held','留出检查')]:
        b=s['splits'][k]
        z,f,t=b['classes']
        assert z+f+t==b['paths'] and b['force']<=f
        print(f"| {label} | {b['slots']:,} | {b['paths']:,} | {z:,} | {f:,} | {b['force']:,} | {t:,} |")
    print()
    print('同一初态的四局始终在同一组。各任务等权，从原模型出发，保留输入标准化参数，微调全部网络层。Adam 学习率 0.0001，每批 2,048 条。用验证集两种取帧的平均交叉熵从第 0 至 8 轮选一次。预先约定只有选中非零轮次且留出开局交叉熵降低才换表。留出集用于决定是否采用，后续以独立五库评测判断策略收益。')
    print()
    print('## 预测效果')
    print()
    print('| 时点与模型 | 交叉熵 | 失败概率均方误差 | 高风险 1% 的失败率 | 覆盖全部失败 |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for j,name in [('initial','开局'),('uniform','局内')]:
        for k,l in [('before','原版'),('after','候选')]:
            x=s[k][j]
            print(f"| {name}，{l} | {x['log_loss']:.6f} | {x['failure_brier']:.6f} | {x['top_rate']:.2%} | {x['coverage']:.2%} |")
    print()
    print('每个任务内按预测的安全失败概率加超时概率排序，边界同分按比例计。下面单看开局，列出每项任务的变化。')
    print()
    print('| 任务 | 留出失败次数 | 原交叉熵 | 新交叉熵 | 原高风险失败率 | 新高风险失败率 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: |')
    for j,t in enumerate(['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']):
        b,c=o['tasks'][j],a['tasks'][j]
        assert b['task']==c['task']==j and b['failures']==c['failures']
        print(f"| {t} | {b['failures']:,} | {b['log_loss']:.6f} | {c['log_loss']:.6f} | {b['top_rate']:.2%} | {c['top_rate']:.2%} |")
    print()
    print('## 改变抽样后能否更准地估计失败率')
    print()
    print(f"单独在 {survey['slots']:,} 个留出初态上，用每个初态四次开局打分的均值定表。目标分布让五项任务各占 20%，任务内均匀。抽样时一半按目标分布，一半按目标概率乘风险或风险平方根后归一化。每个开局再乘目标概率与抽中概率之比，所有方案加权后都得到相同的失败率 {survey['target']:.4%}。")
    print()
    print('| 抽样依据 | 直接抽到失败 | 每局步数 | 等局数方差降幅 | 等步数方差降幅 |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for k,l in [('uniform','任务内均匀'),('previous_risk','原风险'),('current_risk','候选风险'),('previous_root','原风险平方根'),('current_root','候选风险平方根')]:
        x=survey['plans'][k]
        assert abs(x['weighted_failure']-survey['target'])<1.e-10
        print(f"| {l} | {x['draw_failure']:.3%} | {x['cost']:.2f} | {x['save_per_start']:+.2%} | {x['save_per_step']:+.2%} |")
    print()
    print('正数表示比任务内均匀抽样更稳定。计算时对每个初态保留四次成败，按加权失败指示量的二阶矩减均值平方得到方差，等步数再乘平均局长作大样本近似。只在留出集内重新归一化。这是对失败率的估计误差，不能直接换算成策略梯度降幅或测试成功率。')
    print()
    x=survey['plans']
    print(f"按候选风险多抽以后，平均局长从 {x['uniform']['cost']:.2f} 步变成 {x['current_risk']['cost']:.2f} 步，所以等步数降幅小于等开局数降幅。与原风险表相比，等步数降幅从 {x['previous_risk']['save_per_step']:.2%} 增至 {x['current_risk']['save_per_step']:.2%}。候选风险平方根为 {x['current_root']['save_per_step']:.2%}。这些是同一份留出数据的描述值，不据此更换预定抽法。")
    print()
    x=doc['law']['risk']
    print(f"下一组按风险多抽的续训将用全部保留初态生成的固定概率表。大齿轮、16 毫米销、12 毫米销、8 毫米圆杆、RJ45 的抽中份额依次为 "+'、'.join(f"{v:.2%}" for v in x['task'])+"。")
    print()
    print('每个初态都有被抽到的机会，开局权重不超过 2。这个权重还原逐开局期望。小批内的重抽另行补权，条件是已生成的训练池和给定模型参数。整段标准化、策略随更新变化等因素仍会影响最终训练。')
    print()
    print('[微调与选轮](cleanFit131.json) · [留出集复算](cleanSurvey131.json) · [数据采集](clean_labels.py) · [微调代码](clean_fit.py) · [选轮和抽样表](clean_select.py) · [方差核算](clean_survey.py)')


if __name__=='__main__':report(Path(sys.argv[1]))
