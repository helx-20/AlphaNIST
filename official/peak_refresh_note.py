"""Direct dense labels and a joint training comparison over the same 100 gradient steps."""
import sys,json,hashlib
from pathlib import Path

ARM={'base':'只学原标签','dense':'任一次过线计入风险','joint':'共享底层，抽样看原风险'}
TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f(x):
    return f'{x:,.0f}' if int(x)==x else f'{x:,.2f}'


def hits(v,k,tag='failure',i=0):
    return v['table'][k]['groups'][i]['hits'][tag]


def panel(v,original):
    a=original['methods']['prior']
    assert v['n']==original['n']
    assert hits(v,'base')['total']==a['table']['-1']['labels']['failure']['n']
    print('| 关键度 | 前一成原失败 | 其中超力 | 每万抽遇到原失败 | 每百万步遇到原失败 | 回权方差相对均匀 |')
    print('|---|---:|---:|---:|---:|---:|')
    def show(label,n,m,law):
        d=law['failure']
        print(f"| {label} | {f(n)} | {f(m)} | {1.e4*d['drawn']:.2f} | {1.e6*d['drawn']/law['cost']:.2f} | {d['ratio']:.4f} |")
    u=a['table']['-1']['labels']
    show('更新前',u['failure']['top'],u['contact']['top'],a['proposal'])
    for k,label in ARM.items():
        show(label,hits(v,k)['covered'],hits(v,k,'contact')['covered'],v['table'][k]['proposal'])
    print()
    print('相对同样更新一遍、只学原标签的关键度模型，用相同数目的名额比较。')
    print()
    print('| 训练方式 | 原结局 | 新覆盖 | 移出 | 净多覆盖 | 95% 同时区间（局） |')
    print('|---|---|---:|---:|---:|---|')
    for k in ('dense','joint'):
        for tag,label in [('failure','总失败'),('contact','超力')]:
            r=hits(v,k,tag)
            c=v['paired']['items'][k+'_'+tag]
            a,b=c['interval']
            assert abs(c['net']-r['added']+r['removed'])<1.e-5
            ci=f'[{a:+.2f}, {b:+.2f}]' if c['variable'] else '样本内未变'
            print(f"| {ARM[k]} | {label} | {f(r['added'])} | {f(r['removed'])} | {c['net']:+.2f} | {ci} |")
    print()
    print('| 任务 | 全部原失败 | 只学原标签 | 过线计入风险 | 共享底层 |')
    print('|---|---:|---:|---:|---:|')
    for i,label in enumerate(TASKS,1):
        row=[hits(v,k,i=i)['covered'] for k in ARM]
        n=hits(v,'base',i=i)['total']
        print('| '+label+' | '+str(n)+' | '+' | '.join(map(f,row))+' |')


def note(root):
    path=root/'peakRefresh125.json'
    r=json.loads(path.read_bytes())
    d=json.loads((root/'peakRefreshCheck125.json').read_bytes())
    prior=json.loads((root/'peakChoices125.json').read_bytes())
    assert d['fit']==stamp(path) and r['n']==204800 and d['primary']['n']==40960
    assert r['script']==stamp(root/'peak_refresh.py') and d['script']==stamp(root/'peak_refresh_check.py')
    assert r['source']==stamp(root/'peakAudit125formal.json') and prior['test']==d['other']
    a,b=d['primary'],d['transfer']
    j=[f(hits(a,k)['covered']) for k in ARM]
    n=hits(a,'base')['total']
    print('# 实际更新关键度网络时，每 1.25 毫秒的超力信息怎样用')
    print()
    print(f"训练库留出 40,960 局，按原规则失败 {n:,} 局。取关键度前一成，4,096 个名额中，只学原成败覆盖 **{j[0]} 局**。直接把任一次过线计入风险覆盖 **{j[1]} 局**。加辅助输出、让底层共同学习，按原风险抽样覆盖 **{j[2]} 局**。")
    print()
    print('## 三个副本的区别')
    print()
    print('十万轮末关键度模型有三类输出，分别为成功、安全失败和纯超时。三个副本共用 204,800 条训练库记录，起点、打乱顺序和更新次数一致。按原刷新流程更新全部网络层一次，统一用 Adam，每批 2,048 条，学习率 0.0001，共 100 次更新。每个初态一次，等权。策略、奖励、终止和测试保持原样。')
    print()
    print('1. 只学原标签。抽样分数为预测安全失败与纯超时的概率之和。')
    print(f"2. 过线计入风险。每个动作内测 32 次，只要本局出现一次大于 50 牛，关键度的训练标签就归到安全失败。拟合区额外纳入原成功局 {r['new_success']:,} 条，另有 {r['timeout']:,} 条从纯超时改为安全失败。原正式判分不变。")
    print('3. 共享底层。保留第一组的训练目标，另在成功局上预测是否曾有力峰。辅助输出用零权重和 −3.5 的截距初始化，附加交叉熵按整个小批平均。它更新共享特征，最终完全用原三类输出打分，不再把峰值概率加到风险里。')
    print()
    print('## 训练库留出，原噪声')
    print()
    panel(a,prior['primary'])
    print()
    print('## 五库补录，六成噪声')
    print()
    print('五库只作迁移检查。按库与任务分组，每个初态取平均分，同一初态的重复试次一起抽。前一成共 10,240 个名额。')
    print()
    panel(b,prior['transfer'])
    print()
    print('## 如何解读')
    print()
    print(f"每张对照表四项共用 95% 同时区间，均为 10,000 次配对重抽。训练库按任务分层，五库再按库分层，临界倍数分别为 {a['paired']['critical']:.4f} 和 {b['paired']['critical']:.4f}。名单边界固定，并列按比例。只反映试次波动，不涵盖重训模型的不确定性。")
    print()
    print('抽样回算时每层一半均匀，一半按预测风险。失败指标乘以原抽样概率与新概率之比，等步数方差按平均局长乘回权指标的方差计算。每层在原数据中等重，方差基准为均匀抽样。这次补充试验与冻结特征对照使用同一批样本，不能合并当成两批独立证据，更不能直接估算实训成功率。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
