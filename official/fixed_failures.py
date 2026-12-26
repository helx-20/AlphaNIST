"""One random surviving path per complete start vs observing both paths."""
from pathlib import Path
from fractions import Fraction as Q
import sys
from fixed_ledger_note import TAGS,TASKS,check_transition,cohort
from sprint_failures import Counts,collect,decompose,parse

COLUMNS=('roots','raw','both','opposite')
ALL=('acted','roots','raw','extra')
PHASES=('72–76','76–80','合计')


def gather(legs,tag):
    counts=[]
    for arm in (m['arms'][tag] for m in legs):
        s=[[x[k] for k in COLUMNS] for x in arm['tasks']]
        assert len(s)==len(TASKS)
        assert list(map(sum,zip(*s)))==[arm['mature'][k] for k in COLUMNS]
        assert arm['mature']['split']<=arm['mature']['roots']
        assert all(0<=t['both']+t['opposite']<=t['split']<=t['roots'] for t in arm['tasks'])
        counts.append(s)
    cols=[[sum(z[i][j] for z in counts) for j in range(4)] for i in range(len(TASKS))]
    merged=Counts(*map(sum,zip(*cols)))
    total=[sum(z['arms'][tag]['total'][k] for z in legs) for k in ALL]
    assert total[1]+total[3]==total[2]
    assert all(x>=y for x,y in zip(total,(merged.n,merged.roots,merged.paths,merged.both)))
    if tag==TAGS[0]:
        assert merged.diff==merged.both==total[3]==0
    return merged,[Counts(*r) for r in cols],total


def describe(left,right):
    u,v=left[0],right[0]
    matrix,sums,terms,tail=decompose(left,right)
    observed=v.roots-u.roots
    assert v.n<u.n and terms[0]<0 and terms[-1]==v.roots-v.fair
    assert sum(terms[1:3])==v.fair-v.n*u.rate
    assert observed==sum(terms)
    assert observed+v.both==v.paths-u.paths
    return dict(missing=u.n-v.n,loss=-terms[0],new=terms[-1],mix=terms[1],rate=terms[2],
                gained=observed,double=v.both,paths=v.paths-u.paths,tail=tail,
                per_10k=Q(10000)*terms[-1]/v.n,baseline=u,split=v,
                by_task=[(b.diff,b.both,b.roots-a.roots,b.paths-a.paths,b.n) for a,b in zip(left[1],right[1],strict=True)])


def read(root):
    f=[cohort(root,t) for t in (74,76)]
    check_transition(*f)
    d=[parse(root,t) for t in (74,76)]
    assert all(list(one['binary']['tasks'])==list(TASKS) for one in d)
    out={}
    for title,x,fn,tags in (('动态',d,collect,('plain','sprint')),('固定',f,gather,TAGS)):
        rows=out[title]=[describe(*(fn(run,k) for k in tags)) for run in ([x[0]],[x[1]],x)]
        a,b,c=rows
        for col in ('missing','new','gained','double','paths'):
            assert c[col]==a[col]+b[col]
        assert c['loss']==Q(c['missing']*c['baseline'].roots,c['baseline'].n)
        assert sum(row[0] for row in c['by_task'])==2*c['new']
        assert sum(row[2] for row in c['by_task'])==c['gained']
    return out


def render(out):
    yield '# 两种开局表下，多看一条路能补回多少失败开局'
    yield ''
    a,b=(v[-1] for v in out.values())
    yield (f"**动态表补回 {float(a['new']/a['loss']):.1%}，固定表补回 {float(b['new']/b['loss']):.1%}。** "
           f"动态表因开局减少，估计少看到 {float(a['loss']):,.0f} 个失败开局，固定表对应 {float(b['loss']):,.0f} 个。"
           f"两路同时观察带来的额外发现分别为 {float(a['new']):,.1f} 和 {float(b['new']):,.1f} 个。"
           '补回比例上升，主要因为估计损失变小。两套表的单路失败率不同。')
    yield ''
    yield '四组都从同一份 72,000 轮策略开熵续训到 80,000 轮。每套表分别比较独立噪声二分与不分裂。同一个槽多次被抽中计多次。每段排除最后 349 步才出生的开局，确保有足够时间观察结局。只计实际观察数，不乘权重。'
    yield ''
    yield '## 只留一路与两路都看'
    yield ''
    yield '双败只记一个失败开局，另一个失败记为重复路径。一成一败时，若事先等概率挑一路，只能看到半个期望失败。因此多看一路的期望增量是一成一败数的一半。这里没有把多走的步数拿去另开新局。'
    yield ''
    yield '| 表 | 千轮 | 不分裂开局 | 不分裂失败 | 分裂组开局 | 只留一路的期望失败 | 一成一败 | 额外发现/万开局 | 双败 |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|'
    for name,all_rows in out.items():
        for t,y in zip(PHASES,all_rows,strict=True):
            p,q=y['baseline'],y['split']
            yield (f"| {name} | {t} | {p.n:,} | {p.roots:,} | {q.n:,} | {float(q.fair):,.1f} | "
                   f"{q.diff:,} | {float(y['per_10k']):.3f} | {q.both:,} |")
    yield ''
    yield '## 将差值加回去'
    yield ''
    yield '先按同表不分裂组的完整开局失败率，估算少开局带来的变化。单路失败率差按任务构成与任务内失败率拆开，先换构成或先换失败率的两种顺序各占一半。加上多看一路的发现数，得到净增失败开局。再加重复路径，得到净增失败路径。合计行按合并后的失败率重算。'
    yield ''
    yield '| 表 | 千轮 | 少开局带来的变化 | 构成变化 | 任务内失败率变化 | 多看一路 | 失败开局净增 | 重复失败 | 失败路径净增 |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|'
    for name,all_rows in out.items():
        for t,d in zip(PHASES,all_rows,strict=True):
            yield (f"| {name} | {t} | {-float(d['loss']):+,.2f} | {float(d['mix']):+,.2f} | "
                   f"{float(d['rate']):+,.2f} | {float(d['new']):+,.1f} | {d['gained']:+,} | {d['double']:+,} | {d['paths']:+,} |")
    yield ''
    yield '## 合并两段后分任务核对'
    yield ''
    yield '| 表 | 任务 | 完整开局（分裂组） | 额外发现 | 额外发现/万开局 | 失败开局净增 | 重复失败 | 失败路径净增 |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|'
    for name,all_rows in out.items():
        for t,(u,v,r,p,n) in zip(TASKS,all_rows[-1]['by_task'],strict=True):
            assert r+v==p
            yield f'| {name} | {t} | {n:,} | {u/2:,.1f} | {5000*u/n:.3f} | {r:+,} | {v:,} | {p:+,} |'
    yield ''
    yield (f"若再计入尾段出生、结束前已看到的结局，固定表的失败开局净增变为 {b['gained']+b['tail'][1]:+,}，"
           f"失败路径净增 {b['paths']+b['tail'][2]:+,}，其中 {b['double']+b['tail'][3]:,} 条来自双败的第二路。"
           '训练轨迹、抽样和两路的后续动作都可能不同。这份分解只解释失败数据的数量，无法判断测试成功率或训练斜率。')
    yield ''
    yield '[固定表训练统计](FIXED_LEDGER_CN.md) · [动态表训练统计](SPRINT_FAILURES_CN.md) · [固定表实训结果](FIXED_RESULT_CN.md) · [复算](fixed_failures.py)'


if __name__=='__main__':
    print('\n'.join(render(read(Path(sys.argv[1])))))
