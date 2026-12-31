"""Report the forward-only diagnostic without changing stored scores or training probabilities."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from phase_note import TASKS
from phase_signal import summary,H


def ratio(x,y):
    return f'{100*x/y:.3f}%' if y else '无可用分母'


def render(root):
    v=json.loads((root/'phaseSignal120formal.json').read_bytes())
    f=root/'phase120formal.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==v['source']
    src=json.loads(f.read_bytes())
    assert src['proof']['archive']==v['archive'] and v['horizons']==list(H)
    assert v['phase']=='formal' and src['panels']['-1']['all']['n']==102400
    g=v['summary']
    for k,r in g.items():
        rows=[row for row in v['rows'] if k=='-1' or row['task']==int(k)]
        for label,val in summary(rows).items():
            assert val==r[label]
        assert r['force']==src['panels'][k]['force']['n']
        assert 0<=r['silent']<=r['all']['f'][-1]<=r['force']-r['first']
    a=g['-1']
    for key in ('force','silent','first','cells','support'):
        assert a[key]==sum(g[str(t)][key] for t in range(5))
    for tag in ('all','match','control'):
        for k in ('n','won','other'):
            assert a[tag][k]==sum(g[str(t)][tag][k] for t in range(5))
        assert np.array_equal(np.sum([g[str(t)][tag]['f'] for t in range(5)],axis=0),a[tag]['f'])
    x=a['all']
    m=a['match']
    print('# 动作中间的力峰，能否比动作末读数更早提示超力')
    print()
    print(f"十万轮动态重开模型，六成推理噪声。独立补录五库 102,400 局，有 **{x['n']:,} 局**在首次出现内部尖峰时，动作末读数仍低且当步没有结束。后来按原判据超力的有 **{x['f'][-1]} 局**，其中 {x['f'][1]} 局在随后八步内超力。其余有 {x['won']:,} 局成功、{x['other']} 局发生其他失败。")
    print()
    print(f"全部 {a['force']} 局原判超力中，{a['first']} 局在第一步就结束。上述信号覆盖全部超力的 {ratio(x['f'][-1],a['force'])}，扣除首步超力后覆盖 {ratio(x['f'][-1],a['force']-a['first'])}。其中 {a['silent']} 局直到最终动作前都没有在动作末尾读到超过 5 牛，其余 {x['f'][-1]-a['silent']} 局稍后曾出现末值预警。")
    print()
    print('## 如何按当时的信息计数')
    print()
    print('每个动作持续 40 毫秒。若该局到当前动作末尾都没有结束，历次动作末的原读数都不超过 5 牛，而本动作前 31 个子步中第一次出现超过 50 牛的读数，就记一次提醒。以往已有这种内部尖峰的局不再提醒。末值同时超过 5 牛的局也不计入。所有条件在这一步结束时都已知。')
    print()
    print('对每次提醒，在同一库、同一任务、同一动作序号里，找仍未结束且到此时两种信号都没出现的试次。当时没信号的局后来也可能出现信号，这不影响它当时作对照。两组都只看下一动作起的结果。超时、成功和其他安全失败都保留在分母内。')
    print()
    print('|任务|原判超力|首步超力|曾提醒|随后 8 步超力|此后任意步超力|最终成功|能匹配对照|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,name in [*enumerate(TASKS),(-1,'合计')]:
        u=g[str(i)]
        t=u['all']
        print(f"|{name}|{u['force']}|{u['first']}|{t['n']:,}|{t['f'][1]}|{t['f'][-1]}|{t['won']:,}|{u['match']['n']:,}|")
    print()
    print('## 在相同进度比较')
    print()
    print(f"共有 {a['cells']} 个出现提醒的库、任务、动作序号组合，{a['support']} 个有对照。下表保留 {m['n']:,} 次有对照的提醒，排除 {x['n']-m['n']} 次没有对照的提醒。每一行以 {m['n']:,} 为分母。各组合按提醒数加权，用该组合未提醒局的超力率乘以提醒数，再相加得到对照折算量。")
    print()
    print('|从下一步算起|提醒后超力|提醒后超力率|对照折算超力|对照超力率|')
    print('|---|---:|---:|---:|---:|')
    for label,future,ref in zip(('1 步','8 步','32 步','直至本局结束'),m['f'],a['expected'],strict=True):
        print(f"|{label}|{future}|{ratio(future,m['n'])}|{ref:.3f}|{ratio(ref,m['n'])}|")
    print()
    print('同一试次可以在不同动作处作对照，同一初态也可能抽到多次，四个时间窗相互包含。对照量有小数，不能把每个时间窗、动作或试次当成独立实验。只对齐了任务、库、动作序号和既往是否越线，姿态与接触进度未必相同，不能据此认定尖峰导致以后的失败。')
    print()
    print('这里问的是能否在原有超力判定之前给出信号。尖峰本身是否有物理意义还需其他证据。没有用测试轨迹调训练抽样，也未改变阈值、训练输入或评分。复核见 phaseSignal120formal.json、phase120formal.json、phase_signal.py 和 test_phase_signal.py。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
