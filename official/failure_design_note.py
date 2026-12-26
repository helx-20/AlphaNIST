"""Render the validation sample separately from the proposal design."""
import json
from pathlib import Path
import sys
from failure_design import (review,source,FIT,RAW,VAL,AXES,ARMS,CANDIDATES,np)
from failure_joint_note import header,line,fixed,interval

NAME=dict(ten='十档基准',failure='只优化失败权重',joint='三项共同优化',slot='原逐槽表')
TASKS=['大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45']
COLUMNS=['失败权重','原始梯度','固定 Adam 分母']


def read(root):
    d=json.loads((root/'failureReview81.json').read_bytes())
    pins=[d['files'][k] for k in (RAW,FIT,VAL)]
    fit=source(root/FIT,pins[1])
    assert d==json.loads(json.dumps(review(root,*pins),allow_nan=False))
    return d,fit


def finding(d,k):
    name=NAME[k]
    vals=[d['intervals']['rows'][k+':'+a] for a in AXES]
    rising=[g for g,t in zip(COLUMNS[1:],vals[1:],strict=True) if t['joint'][0]>0.]
    benefit=d['arms'][k]['ess_per_10k']/d['arms']['ten']['ess_per_10k']-1.
    np.testing.assert_allclose(benefit,1./(1.+vals[0]['value'])-1.,atol=1.e-11)
    if d['same_direction'][k]:
        outcome='三个指标的同时区间均低于零'
    elif vals[0]['joint'][1]<0. and rising:
        outcome='失败权重指标下降，但'+ '、'.join(rising)+'指标上升'
    elif vals[0]['joint'][1]<0.:
        outcome='失败权重指标下降，尚未确认两列梯度都改善'
    elif vals[0]['joint'][0]>0.:
        outcome='失败权重指标反而上升'
    else:
        outcome='失败权重指标的区间包含零'
    return f'{name}时，每万步有效失败数估计变化 {benefit:+.2%}。{outcome}。'


def render(d,fit):
    print('# 开局概率怎样兼顾失败权重和策略梯度')
    print()
    print('**'+finding(d,'failure')+'**')
    print()
    print(finding(d,'joint'))
    print()
    print('![成功局的梯度大小与三种开局方案的相对变化](failureReview81.png)')
    print()
    print('两张候选表都只用十档分布下的 96 个双卡批拟合。下文用独立采集的逐槽分布 96 批估计换表后的表现，'
          '没有在这两张新表上重新训练。每个原开局只看未分裂的原道。中途分裂的直接试验见[成功与失败的梯度对照](FAILURE_JOINT_RESULT_CN.md)。')
    print()
    print('## 留出样本上，每万步遇到多少次有效失败')
    print()
    a=d['arms']
    b=a['ten']
    print(f"同一批 {b['starts']:,} 个普通候选开局用于估计局长和失败权重。目标是五个任务各占 20%，任务内每个初态等概率。"
          f"共享的目标失败率估计为 {fixed(b['mu'],4)}。所有权重按目标概率除以对应表的抽样概率计算。")
    print()
    header('开局方案','平均步数','失败时平均权重','每万步失败数','有效数占比','每万步有效失败数')
    for k in ARMS:
        v=a[k]
        line(NAME[k],f"{v['C']:.2f}",f"{v['mean']:.4f}",f"{v['positive_rate']:.3f}",
             fixed(v['equal_fraction']),f"{v['ess_per_10k']:.3f}")
    print()
    print('有效数占比只在失败开局中计算，等于权重均值的平方除以权重平方的均值，相同权重时为 100%。每万步失败数乘以这个比例，'
          '得到最后一列。权重越小通常能碰到更多失败，但权重分散、局长增加都会抵消一部分收益。')
    print()
    print('## 等步数下的三个指标')
    print()
    print(f"各项为相对十档表的百分比变化，负数表示降低。失败项为平均局长乘以全体开局的失败权重平方均值，成功时权重记为零。"
          f"梯度项来自同批独立预留的 {b['refs']:,} 个参照开局，分别取原始梯度和固定 Adam 分母缩放后按步中心化的二阶矩，再乘以候选池的平均局长。")
    print()
    header('方案减十档','失败权重','原始梯度','固定 Adam 分母')
    rows=d['intervals']['rows']
    for k in ARMS[1:]:
        line(NAME[k],*[interval(rows[k+':'+axis]) for axis in AXES])
    print()
    print(f"九项共用双卡批配对重抽 {d['draws']:,} 次，种子 {d['seed']}。95% 同时区间的临界倍数为 {d['intervals']['critical']:.5f}。"
          '逐槽表在同一组内的概率比例与十档表不同，逐槽自身一行直接使用原始统计量。未把组质量当作每个初态的概率。')
    print()
    print('## 从哪些任务调出开局')
    print()
    table=fit['layout']
    labels=np.array(table['labels'])
    masses=np.array(table['mass'])
    ten=np.bincount(labels[:,0],weights=masses)
    f,j=[fit['solutions'][k] for k in CANDIDATES]
    header('任务','初态数','组数','十档基准','只优化失败权重','三项共同优化')
    for i,t in enumerate(TASKS):
        line(t,f"{table['task_n'][i]:,}",int((labels[:,0]==i).sum()),fixed(ten[i]),
             fixed(f['task_mass'][i]),fixed(j['task_mass'][i]))
    print()
    print(f"先按任务，再依风险顺序合并相邻整档。共 {len(labels)} 组，最小组占十档表的 {fixed(masses.min(),3)}。"
          '两张新表都只调整各组总概率，保留十档表的组内比例。每槽的概率至少是全库均匀概率的一半。')
    print()
    print(f"只优化失败权重时，相对十档重新分配了 {fixed(f['variation'])} 的开局概率。"
          f"三项共同优化时为 {fixed(j['variation'])}。后者最小化三项相对十档比值的最大值。"
          f"拟合样本中这个最大值为 {j['cost']:.8f}，与切平面下界相差 {abs(j['gap']):.2g}。"
          '这个差只检查求解精度。留出误差见上表的同时区间。')
    if fit['pooled']:
        print()
        print('拟合中出现非正组系数，按所属任务的概率比例分摊该列总量。留出核算保留原值。')
    print()
    print('固定策略为第 72,000 轮开熵模型。换表计算要求给定初态后的轨迹分布不改变。结果只覆盖这些分组能调节的部分。'
          '实际更换初态抽样会改变中途分裂时的竞争，不能用这里的数字预测新名单。区间不包含策略重训、拟合批次变化或后续选择的影响。')
    print()
    print('[计算约定](FAILURE_OPT_CN.md) · [拟合参数](failureFit81.json) · [独立检验](failureReview81.json)')


if __name__=='__main__':
    render(*read(Path(sys.argv[1])))
