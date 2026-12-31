"""Post-hoc interpretation of changes in the proposal, not a comparison of trained models."""
from pathlib import Path
import json,sys
from hashlib import sha256

TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']
EFFECTS={'root':'对概率开方','calibration':'按任务校准原关键度','history':'失败预测增加上局结局与局长','cost':'分数除以预测步数的平方根'}
PAIRS={'S_P':'仅开方 相对 原表','H_P':'历史与成本校准 相对 原表',
       'H_S':'历史与成本校准 相对 仅开方','D_S':'含全部力信息 相对 仅开方','D_P':'含全部力信息 相对 原表'}


def show(v):
    return f"{v['value']:+.3f} [{v['joint'][0]:+.3f}, {v['joint'][1]:+.3f}]"


def report(root):
    d=json.loads((root/'visitFactor105.json').read_bytes())
    for k,v in [('visitForce105.json',d['base']),('visit_factor.py',d['script'])]:
        assert sha256((root/k).read_bytes()).hexdigest()==v
    t=d['statistics']['tests']
    assert len(t)==36 and len(d['rows'])==3
    assert abs(sum(t['mean_'+k]['value'] for k in EFFECTS)-t['mean_H_P']['value'])<1.e-10
    print('# 只用原关键度，把分数开平方能做到多少')
    print()
    print('**仅把原关键度开平方，再分配抽样份额，三段平均方差降 2.80%。** '
          '加上任务校准、历史与成本信息，合计降 4.39%。再加全部接触力记录，合计降 4.93%。'
          '三者都以同一张原关键度对照表为分母。')
    print()
    print('这是对[后续三段复访](VISIT_FORCE_RESULT_CN.md)的事后分析。比较的是给定步数下，回权估计原分布失败率的方差。'
          '训练库里五个任务各占两成，每个任务内一半均匀、一半按分数。原表在这里指按任务等重后使用原关键度，'
          '真实训练还会跨任务分配开局与读档重开。这里不直接估计训练梯度。')
    print()
    print('## 为什么少抽到一些失败，反而可能估得更准')
    print()
    print('例如，高风险初态和普通初态的原分数相差 100 倍。开平方后，按分数分配的那一半份额相差 10 倍。'
          '这样普通初态更容易入选，碰到意外失败时需要补回的权重变小。表中每万抽失败数为抽样时的预计原始计数，方差比已按实际概率回权。')
    print()
    print('| 窗口（千轮） | 原分数每万抽失败 | 开方每万抽失败 | 原分数平均步数 | 开方平均步数 | 原方差比 | 开方方差比 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,r in zip([108,112,116],d['rows'],strict=True):
        p,s=r['stats']['000'],r['stats']['100']
        print(f"| {k-4}–{k} | {p['draw']:.2f} | {s['draw']:.2f} | {p['cost']:.2f} | {s['cost']:.2f} | {p['ratio']:.5f} | {s['ratio']:.5f} |")
    print()
    print('## 直接替换一张表')
    print()
    print('每格为相对于该行参照的方差变化百分数和同时 95% 区间。负值表示改善。最后一列将三段的相对差等权平均。')
    print()
    print('| 比较 | 104–108 千轮 | 108–112 千轮 | 112–116 千轮 | 平均 |')
    print('|---|---|---|---|---|')
    for k,label in PAIRS.items():
        print('| '+label+' | '+' | '.join(show(t[f'{v}_{k}']) for v in (108,112,116,'mean'))+' |')
    print()
    print('## 把 4.39% 的变化拆开')
    print()
    print('四个改动分别为开方、按任务重新校准、在校准模型中加入历史结局与步数、除以预测步数的平方根。'
          '规定先校准再加历史，得到 12 种先后顺序。每一步都把方差差值除以最初对照表的方差，再对各顺序取平均。'
          '每个顺序内四项都加回历史与成本校准相对原表的总差。以下单位为原表方差的百分点。')
    print()
    print('| 改动 | 104–108 千轮 | 108–112 千轮 | 112–116 千轮 | 平均 |')
    print('|---|---|---|---|---|')
    for k,label in EFFECTS.items():
        print('| '+label+' | '+' | '.join(show(t[f'{v}_{k}']) for v in (108,112,116,'mean'))+' |')
    print()
    print('开方单独用时降约 2.80%，在不同次序中平均贡献约 1.78 个百分点。按任务校准也会压缩分数差异，'
          '两者的作用有重叠。历史结局与步数在失败预测中的平均贡献区间含零。预测成本一直使用同一套历史输入，'
          '不能据此说局长无用。各项分解依赖所列公式和排序规则，不能视为独立训练效果。')
    print()
    print('## 12 张表的方差比')
    print()
    print('各列以对应时段任务内均匀抽样的方差为 1。校准只用十万至十万四千轮两卡首次复访。'
          '风险模型只用原关键度时，按任务拟合 logit(下一次失败率) = 截距 + 斜率 × logit(原关键度)。')
    print()
    print('| 失败预测输入 | 概率开方 | 除以步数平方根 | 104–108 | 108–112 | 112–116 |')
    print('|---|---|---|---:|---:|---:|')
    for k in sorted(d['rows'][0]['stats']):
        l,p,c=map(int,k)
        head=['原关键度','任务校准','任务校准加历史'][p]
        print('| '+head+' | '+['否','是'][l]+' | '+['否','是'][c]+' | '+' | '.join(f"{v['stats'][k]['ratio']:.5f}" for v in d['rows'])+' |')
    print()
    print('| 任务 | 原关键度的对数几率斜率 | 截距 |')
    print('|---|---:|---:|')
    for k,a in zip(TASKS,d['coefficients'],strict=True):
        s=a['beta'][1]/a['scale'][0]
        print(f"| {k} | {s:.4f} | {a['beta'][0]-s*a['center'][0]:+.4f} |")
    print()
    print(f"按初态对齐三段 10,000 次共同重抽，36 项同时区间的临界倍数为 {d['statistics']['critical']:.5f}。"
          '与主表的检验项数不同，点估计相同的项区间也会略变。已核对 12 种次序和 24 个数值导数。')
    print()
    print('[分解数据](visitFactor105.json) · [计算方法](visit_factor.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
