"""Tables for conditional first-episode savings and realized costs."""
import json
from pathlib import Path
import sys

TITLE={'random':'随机','mixture':'原混合分','weighted':'加权失败方差',
       'duration':'加权失败方差除时长','head':'单独学习'}
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
AGES=('32','64','96','128','all')


def pct(x):
    return f'{x*100:+.4f}%'


def span(x):
    if x is None:
        return '重抽恒同'
    return '['+', '.join(map(pct,x))+']'


def title(name):
    return ' 减 '.join(TITLE[x] for x in name.split('_minus_'))


def table(d,arms):
    stats=d['statistics']
    assert d['batches']==64 and stats['defined'] and stats['replicates']==10000
    assert stats['n']==16 and len(arms)==4 and len(d['raw'])==128
    allrow=d['desc']['all']
    assert allrow['denominator']==491520 and allrow['references']==16384
    assert sum(d['desc'][a]['union'] for a in AGES[:4])==allrow['union']
    point=stats['comparisons']['all']
    print('## 完整后缀的实际成本和净变化\n')
    print(f"64 个双卡批次有 {allrow['denominator']:,} 个候选开局、{allrow['references']:,} 个独立基准开局。四份名单取并集后，对 {allrow['union']:,} 个来源各走两条后缀，其中 {allrow['intersection']:,} 个来源被四种规则共同选中。")
    print(f"基准平均局长为 {stats['averages'][-1][0]:.2f} 步。下表用两路到首次终止的平均值估计多走一条的成本。净变化为相对不分裂的每步方差变化，负值有利。它只适用于独立开局的线性梯度近似。\n")
    print('| 选源规则 | 来源数 | 每份副本步数 | 平均原权重 | 额外步数 / 基准步数 | 节省方差 / 原方差 | 净变化 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for j,k in enumerate(arms):
        z=allrow['groups'][k]
        n=z['n']
        r=point[k]
        avg=stats['averages'][-1]
        c,v=avg[:2]
        t,g=avg[2+j],avg[6+j]
        assert abs(g-z['g']/allrow['denominator'])<1.e-7*max(abs(g),1.)
        assert abs(t-z['d']/allrow['denominator'])<1.e-9
        assert abs((1+t/c)*(1-g/v)-1-r['net'])<1.e-10
        print(f"| {title(k)} | {n:,} | {z['d']/n:.2f} | {z['weight']:.3f} | {pct(t/c)} | {pct(g/v)} | {pct(r['net'])} | {span(r.get('joint'))} |")
    print('\n## 同一批次直接相减\n')
    print('差值为两组净变化之差，负值表示左边的规则更省。表中多个对照共用同一批基准和重复选中的后缀。\n')
    print('| 两种选源规则 | 差值 | 单项 95% 区间 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|')
    for k,z in point.items():
        if k not in arms:
            print(f"| {title(k)} | {pct(z['net'])} | {span(z.get('single'))} | {span(z.get('joint'))} |")
    print('\n## 按复制时点拆开\n')
    print('时点在动作执行前。每一行只同本时点的独立基准比较。预计和实测的步数均为所选来源的平均值。每份副本按原开局权重平方计收益，步数不加权。\n')
    print('| 已走步数 | 选源规则 | 来源数 | 预计剩余 | 实测剩余 | 净变化 | 同时 95% 区间 |')
    print('|---:|---|---:|---:|---:|---:|---:|')
    for a in AGES[:4]:
        for k in arms:
            d1=d['desc'][a]['groups'][k]
            q=stats['comparisons'][a][k]
            n=d1['n']
            if k=='head':
                exp=d['pred'][a][k]['forecast']*n
            else:
                exp=sum(i['expected'] for i in d1['by_task'])
            print(f"| {a} | {title(k)} | {n:,} | {exp/n:.1f} | {d1['d']/n:.1f} | {pct(q['net'])} | {span(q.get('joint'))} |")
    print('\n## 所选来源的任务构成\n')
    print('| 选源规则 | '+' | '.join(TASKS)+' |')
    print('|---|'+'---:|'*5)
    for k in arms:
        print('| '+title(k)+' | '+' | '.join(str(e['n']) for e in allrow['groups'][k]['by_task'])+' |')
    print(f"\n同时区间覆盖四个时点及等权合并各七项差，共 35 项。每个时点内把两个进程作为一批配对重抽，按标准误缩放后最大绝对偏差的 95% 分位数为 {stats['multiplier']:.3f}。区间以已拟合的中心和选源打分为条件。两份中心向量的余弦相似度为 {d['fit_summary']['cosine']:.3f}。")
    print('\n测量限定在每局的一个固定时点。副本占用的实际仿真步骤、数值分歧以及一批内竞争名额都会影响外推。连续训练中的真实占道、优势标准化和成功率仍需另查。')


if __name__=='__main__':
    path=Path(sys.argv[1])
    d=json.loads((path/'cycle76formal.json').read_text())
    assert d['version']=='fz9' and not d['pilot']
    print('# 一次分裂节省的梯度方差和多走一步的成本\n')
    print('[预先确定的测量方式](CYCLE_CN.md) · [汇总数据](cycle76formal.json) · [独立选源验证方案](FORK_HEAD_CN.md)\n')
    g=d['desc']['all']['groups']
    baseline=d['statistics']['averages'][-1]
    assert g['duration']['d']<g['weighted']['d'] and g['duration']['efficiency']>g['weighted']['efficiency']
    print('**把预计剩余步数算进去后，同样数量的副本节省了更多的每步梯度方差。** '
          f"只按加权失败方差选源，每条后缀平均走 {g['weighted']['d']/g['weighted']['n']:.1f} 步。"
          f"再除预计时长，变为 {g['duration']['d']/g['duration']['n']:.1f} 步。"
          f"每多走一步，估计省下的梯度方差从 {g['weighted']['efficiency']:.1f} 升至 {g['duration']['efficiency']:.1f}，"
          f"无分裂时基准方差与步数之比约为 {baseline[1]/baseline[0]:.1f}。")
    print()
    z=d['statistics']['comparisons']['all']
    assert z['duration_minus_random']['joint'][1]<0 and z['duration']['joint'][0]<0<z['duration']['joint'][1]
    print('合并四个时点看，按时长调整的规则优于随机选源。与完全不分裂相比，净变化的同时区间仍跨过零。原混合分的净成本为正。'
          '这是同一策略下的开局对照，不能根据两组各自的区间判定两者之差。下一批独立数据直接比较专门训练的打分和这些规则。\n')
    table(d,['random','mixture','weighted','duration'])
