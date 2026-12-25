"""Attribute observed training failures using exact fractions. No additional simulation."""
from pathlib import Path
from fractions import Fraction as Q
import sys
from sprint_ledger_note import parse,TITLES,INTERVAL

class Counts:
    def __init__(self,n,f,b,d):
        assert type(n)==int and n>0
        assert all(type(x)==int and x>=0 for x in (f,b,d))
        assert 0<=f-2*b-d<=n-b-d
        self.n,self.paths,self.both,self.diff=n,f,b,d
        self.roots=f-b
        self.fair=Q(2*(f-b)-d,2)
        self.rate=self.fair/n
        assert self.fair+Q(d,2)==self.roots<=self.n

def collect(runs,key):
    fields=('roots','raw','both','opposite')
    tasks=runs[0]['binary']['tasks']
    assert all(z['binary']['tasks']==tasks for z in runs)
    def part(i,k):
        return sum(z['binary']['groups'][key]['tasks'][i][k] for z in runs)
    v=[[part(i,k) for k in fields] for i in range(len(tasks))]
    a=list(map(sum,zip(*v)))
    assert a==[sum(r[k] for z in runs for r in z['selected_ages'][key]) for k in fields]
    c=Counts(*a)
    full=[sum(z['traffic']['groups'][key]['total'][k] for z in runs)
          for k in ('acted','roots','raw','extra')]
    assert full[1]+full[3]==full[2]
    assert all(x>=y for x,y in zip(full,(c.n,c.roots,c.paths,c.both)))
    if key=='plain':
        assert c.both==c.diff==full[3]==0
    return c,[Counts(*r) for r in v],full

def decompose(x,y):
    a,aa,end=x
    b,bb,full=y
    assert not a.both and not a.diff
    assert sum(r.n for r in aa)==a.n and sum(r.n for r in bb)==b.n
    m=[]
    for left,right in zip(aa,bb,strict=True):
        p,q=Q(left.n,a.n),Q(right.n,b.n)
        r,s=left.rate,right.rate
        cells=[(q-p)*r,q*(s-r),(q-p)*s,p*(s-r)]
        assert sum(cells[:2])==sum(cells[2:])==q*s-p*r
        mix,rate=[(i+j)/2 for i,j in zip(cells[:2],cells[2:])]
        m.append((p,q,r,s,*cells,mix,rate))
    sums=list(map(sum,zip(*m)))
    for j in [4,6,8]:
        assert sums[j]+sums[j+1]==b.rate-a.rate
    pieces=[(b.n-a.n)*a.rate,b.n*sums[8],b.n*sums[9],Q(b.diff,2)]
    assert sum(pieces)==b.roots-a.roots
    assert sum(pieces)+b.both==b.paths-a.paths
    tail=[full[i]-end[i]-d for i,d in enumerate([b.n-a.n,b.roots-a.roots,b.paths-a.paths,b.both])]
    assert tail[1]+tail[3]==tail[2]
    return m,sums,pieces,tail

def note(root):
    runs=[parse(root,k) for k in [74,76]]
    cases=[(INTERVAL[z['seed']],[z]) for z in runs]+[('合计',runs)]
    tables={name:{k:collect(rr,k) for k in TITLES} for name,rr in cases}
    xx=tables['合计']
    a=xx['plain'][0]
    b=xx['sprint'][0]
    rows,sums,parts,edge=decompose(xx['plain'],xx['sprint'])
    assert parts[0]<0 and a.roots>b.roots
    print('# 多看一路能补回多少失败开局\n')
    print(f"**新版少开 {a.n-b.n:,} 局。按不分裂组的失败率估算，这会少观察约 {-float(parts[0]):,.0f} 个失败开局。"
          f"同时看两路能多发现 {float(parts[3]):,.0f} 个，补回 {float(-parts[3]/parts[0]):.1%}。** "
          f"实际完整记录少 {a.roots-b.roots:,} 个失败开局。这里统计训练时实际抽到的开局，同一个槽重复抽中分开计。\n")
    print('每段按出生时刻留足 350 步，保证每局都能观察到自然终止。以至少一路失败计一个失败开局。'
          '若在已分裂的一对中等概率只看一路，一成一败只算半次，双败算一次。直接算期望，无需重新抽签。'
          '没有把省下来的步数拿去重开，也没有重放不分裂的训练。\n')
    print('## 从完整开局到失败路径\n')
    print('|千轮|版本|开局|只看一路的期望失败数|每万开局|一成一败|失败开局|双败|失败路径|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,d in tables.items():
        for k,(u,_,_) in d.items():
            print(f'|{name}|{TITLES[k]}|{u.n:,}|{float(u.fair):,.1f}|{float(u.rate*10000):.4f}|{u.diff:,}|{u.roots:,}|{u.both:,}|{u.paths:,}|')
    print('\n先保持不分裂的失败率，把数量换成该组开局数。再按该组开局数折算构成与任务内率的影响，最后加上一成一败数的一半。'
          '这些项合起来得到失败开局差。再加双败数得到失败路径差。两段合计先合并任务计数再分解，分项不必等于前两段之和。\n')
    print('|千轮|相对不分裂|开局数量|任务构成|任务内失败率|多看一路|失败开局差|失败路径差|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for name,d in tables.items():
        for k in ('price','sprint'):
            _,_,z,_=decompose(d['plain'],d[k])
            print(f'|{name}|{TITLES[k]}|'+''.join(f'{float(i):+,.1f}|' for i in z)+
                  f'{int(sum(z)):+,}|{int(sum(z))+d[k][0].both:+,}|')
    print('\n## 同样只看一路，每万开局变化多少\n')
    print('每项任务用实际占比乘本任务内失败率。若先换占比，构成项用旧率、任务内项用新占比。反过来则用新率、旧占比。'
          '上表用两种次序的均值。下面分别列出两种次序，单位都是每万次开局。\n')
    print('|版本|先换构成，构成项|任务内项|后换构成，构成项|任务内项|平均构成项|平均任务内项|合计|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k in ('price','sprint'):
        _,v,_,_=decompose(xx['plain'],xx[k])
        print(f'|{TITLES[k]}|'+''.join(f'{float(s*10000):+.4f}|' for s in v[4:]+[v[8]+v[9]]))
    print('\n新版减不分裂，最后两列均以全体开局为分母。训练中的任务占比由抽样和轨迹共同决定，五库测试则始终五任务等权。\n')
    print('|任务|不分裂占比|新版占比|不分裂每万局|新版每万局|构成贡献|率变化贡献|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,values in zip(runs[0]['binary']['tasks'],rows,strict=True):
        p,q,r,s,*_,x,y=values
        print(f'|{name}|{float(p):.3%}|{float(q):.3%}|{float(10000*r):.2f}|{float(10000*s):.2f}|{float(10000*x):+.4f}|{float(10000*y):+.4f}|')
    print(f"\n加入两段末尾不足 350 步的开局后，新版减不分裂的失败开局差再变 {edge[1]:+,}，合计 {b.roots-a.roots+edge[1]:+,}。"
          f"失败路径差再变 {edge[2]:+,}，合计 {b.paths-a.paths+edge[2]:+,}。尾部只计已出结果的路径。"
          '各组策略和采样表也随训练改变，以上只分解实际记录，不单独归因于分裂。\n')
    print('[开局与副本原表](SPRINT_LEDGER_CN.md) · [计算](sprint_failures.py) · [五库结果](SPRINT_RESULT_CN.md)')

if __name__=='__main__':
    note(Path(sys.argv[1]))
