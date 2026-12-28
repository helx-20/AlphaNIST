"""Tabulate exposure and incidence. Each task and age has its own empirical hazard."""
import numpy as np
from pathlib import Path
import sys,os,json
from dense_exposure import digest
from fresh_note import read as verify_mass,TASKS,BANDS,CODES
from fresh_age import review
from fresh_incidence import reach,delta,split

PAIRS=(('M','P'),('MR','M'),('MR','P'))


def load(home,k,c,axis):
    ref=home/f'freshMass103{k}{c}.json'
    path=home/f'freshAge103{k}{c}.json'
    obj=json.loads(ref.read_bytes())
    ix=json.loads(path.read_bytes())
    assert ix['k']==k and ix['arm']==c and ix['mass']==digest(ref)
    assert ix['ages']==[1,350] and ix['order']==['count','draw','tick']
    assert ix['outcomes']==['success','safety','timeout'] and ix['layers']==['fresh','to33','late_safety']
    w=verify_mass(home,k,c)
    assert ix['denominators']==w['b'].sum(1).tolist()
    h,g=np.asarray(ix['hist']),np.asarray(ix['strata'])
    review(h,g,obj)
    assert axis in (0,1)
    scale=100/ix['denominators'][axis]
    return h[1+axis]*scale,g[1+axis]*scale


def risk(z):
    if z[0]==0:
        assert z[1]==0
        return '—'
    return f'{z[1]/z[0]*100:.3f}%'


def check_identity(a,b):
    raw=split(a,b)
    for key in ('cross','action'):
        v=sum(split(h[None],l[None])[key] for h,l in zip(a,b,strict=True))
        np.testing.assert_allclose(v,raw[key],atol=1e-12)
    parts=[split(a,b,x,y) for x,y in ((33,64),(65,128),(129,256),(257,350))]
    np.testing.assert_allclose(sum(y['action'] for y in parts),raw['action'],atol=1e-12)
    return raw


def render(home,end):
    assert end in (92,96,100)
    d={(k,j):{c:load(home,k,c,j) for c in CODES} for k in range(88,end+1,4) for j in [0,1]}
    print('# 走到第 33 步的局更多了，还是走到以后更容易失败？')
    print()
    print(f"接续[从头开局对照](FRESH_MASS_{end}_CN.md)。P 为原库，M 为初态份数加一倍，MR 为加一倍且允许安全失败前八步重开。只分析各线的训练记录。读档不计入失败，按抽样表和从头概率折回原库。主表两卡合并，同一时刻平均，再对时刻等权。")
    print()
    print('同一条仿真道，下一次重置与本次重置的时钟差给出完整时长。先用全部重置记录求差，再取有足够时限的样本。第 32 步结束不进入第 33 步，第 33 步结束计入当步在场。安全失败优先，纯超时只在第 350 步。每个任务逐步核对在场数的减少恰好等于三种结局之和。')
    print()
    r=d[end,1]
    m,p,t=(r[v][0] for v in ['M','P','MR'])
    x=split(m,p)
    y=split(t,m)
    print(f"**第 {end-4}–{end} 千轮**，M 相比 P 每百次开局的晚期安全失败差为 {x['net']:+.4f}。走到第 33 步的数量变化贡献 {x['cross'][0]:+.4f}。如果把第 33 步以后每一步还有多少局在场都算上，在场量这项贡献变为 {x['action'][0]:+.4f}。进入晚期后，局面还会持续多久也影响累计风险。")
    print()
    print(f"加上重开后，MR 相比 M 的晚期安全失败差为 {y['net']:+.4f}。按单步拆，在场量项为 {y['action'][0]:+.4f}，当步安全失败比例项为 {y['action'][1]:+.4f}。这些都是从头走的开局。")
    print()
    def fmt(v):
        return ' | '.join(f'{x:+.5f}' for x in v)
    print('## 每百局的晚期安全失败差')
    print()
    print('每个任务单独计算。进入量 E 为折回原库后每百次开局走到第 33 步的局数，r 为其中后来安全失败的比例。下表左半将两个组之间的差值精确写成 ΔE × 两组平均 r 加上两组平均 E × Δr。右半改为对每一步用当步在场数和当步安全失败比例做同样的拆分，再把第 33–350 步相加。两半各自加回总差。若一侧无人到达，该部分只计净差，放入单侧列。')
    print()
    print('| 截止千轮 | 比较 | 总差 | 进入量 | 进入后失败比例 | 单侧 | 逐步在场量 | 当步失败比例 | 单侧 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for (k,j),arms in d.items():
        if j==0:
            continue
        for c,b in PAIRS:
            s=check_identity(arms[c][0],arms[b][0])
            print(f"| {k} | {c}−{b} | {s['net']:+.5f} | {fmt(s['cross'])} | {fmt(s['action'])} |")
    print()
    print('进入后的比例由实际幸存的轨迹构成。条件风险变化可能来自进入者的状态分布、策略和训练历史，无法据此判定某一步的动作是原因。两种拆法分别回答进入整个晚期和进入每个时刻的问题，不能将两者相加。')
    print()
    print('## 分任务核对')
    print()
    print('进入量按每个任务原始目标质量 20% 换算为每百局的局数，其余三列是进入后发生安全失败的比例。最后两列是对五任务总体失败率差的贡献，单位为百分点。')
    print()
    print('| 截止千轮 | 任务 | 进入量 P / M / MR | P 风险 | M 风险 | MR 风险 | M−P 贡献 | MR−M 贡献 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for (k,j),arms in d.items():
        if j==0:
            continue
        for t,label in enumerate(TASKS):
            z=[(reach(a[t])[32],a[t,32:,1].sum()) for a,g in arms.values()]
            starts=' / '.join(f'{v[0]*5:.2f}' for v in z)
            print(f'| {k} | {label} | {starts} | '+' | '.join(map(risk,z))+' | '+
                  fmt([z[1][1]-z[0][1],z[2][1]-z[1][1]])+' |')
    print()
    print('## 按历史层和任务进一步拆分')
    print()
    print('同一任务再按第 76–84 千轮历史分六层，各自按第 33 步进入量拆分后合并。第一张表中各任务内部的构成变化有一部分会在这里计入进入量。')
    print()
    print('| 截止千轮 | 比较 | 历史层 | 总差 | 进入量 | 进入后失败比例 | 单侧 |')
    print('|---:|---|---|---:|---:|---:|---:|')
    for (k,j),arms in d.items():
        if j==0:
            continue
        for c,b in PAIRS[:2]:
            a,x=arms[c][1],arms[b][1]
            for g,name in [*enumerate(BANDS),(slice(None),'合计')]:
                y=delta(a[:,g,2],x[:,g,2],a[:,g,1],x[:,g,1])
                print(f'| {k} | {c}−{b} | {name} | {y.sum():+.5f} | {fmt(y)} |')
            assert abs(y.sum()-split(arms[c][0],arms[b][0])['net'])<1e-10
    print()
    print('## 将分母换成所有开局')
    print()
    print('开局多的时刻占比更大。此处仍在各任务内拆分后相加，单位为百分点。')
    print()
    print('| 截止千轮 | 比较 | 总差 | 进入量 | 进入后失败比例 | 单侧 | 逐步在场量 | 当步失败比例 | 单侧 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for (k,j),arms in d.items():
        if j==1:
            continue
        for c,b in PAIRS:
            s=check_identity(arms[c][0],arms[b][0])
            print(f"| {k} | {c}−{b} | {s['net']:+.5f} | {fmt(s['cross'])} | {fmt(s['action'])} |")
    print()
    for k in range(88,end+1,4):
        print(f'- {k} 千轮  '+' · '.join(f'[{c}](freshAge103{k}{c}.json)' for c in CODES))
    print('- [起止时钟](fresh_age.py) · [差值分解](fresh_incidence.py) · [测试](test_fresh_age.py)')


if __name__=='__main__':
    home=Path(sys.argv[1]).resolve()
    os.chdir(home)
    render(home,int(sys.argv[2]))
