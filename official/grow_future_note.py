"""Read back all primary and full training windows after the uniform extension ends."""
from pathlib import Path
import sys
from grow_progress import here,digest,signed
from grow_future import AGES,BASE,METHODS,windows

LABEL={'growplain':'不分裂','growtree':'加分裂'}


def check(root):
    z=here(root,'future65.json')
    assert z['control']==BASE and z['budget']==7000 and len(z['checks'])==2
    for m in (BASE,*METHODS):
        f=root/f'Search{m.capitalize()}S68U7000.json'
        assert digest(f)==z['sources'][m]
    for a,(j,first,last) in zip(z['windows'],windows(7000),strict=True):
        assert (a['index'],a['first'],a['last'],a['through'])==(j,first,last,last+350)
        count,safe,late=a['counts']
        assert count==sum(r['end']-r['begin'] for r in a['ranks'])
        assert 0<=safe+late<=count<=a['steps']<=350*count
        for i,v in enumerate(a['ranks']):
            proof=z['checks'][i]
            assert v['seed']==proof['seed']==68+i
            assert v['floor']==max(proof['offsets'][m][j] for m in METHODS)
            assert (v['begin']>=v['floor'] or v['begin']==v['end']) and v['dropped']>=0
        k=sorted({0,max(0,j-1),j})
        assert set(a['methods'])=={'uniform',*(m+str(t) for m in METHODS for t in k)}
        for method,r in a['methods'].items():
            v,s,t,e=r['per_10k']
            assert abs(s+t-v)<1.e-9 and 0<e<=v+1.e-9
            assert all(0<=x<=y<=1.+1.e-9 for x,y in zip(r['top1'],r['top10'],strict=True))
        u=a['methods']['uniform']['per_10k']
        assert abs(u[0]-10000*(safe+late)/a['steps'])<1.e-9
    return z


def label(w):
    return f"{AGES[w['index']]}–{58+w['through']//32000}"


def pm(x):
    return f'{x:+.3f}'.replace('-','−')


def compare(w,m):
    j=w['index']
    assert j>0
    vals=w['methods']
    return vals[m+str(j)],vals[m+str(j-1)],vals[m+'0']


def render(z):
    brief=[w for w in z['windows'] if w['index'] and w['through']==(2*w['index']+1)*32000]
    assert len(brief)==3
    print('# 延训时更新 criticality，能多找到多少后续失败？\n')
    print('只使用同预算均匀 PPO 的后续训练开局和结局。以同一时间窗内新版减上一版为主，'
          '另列一直沿用 58,000 轮表的结果。两条线均只借用首帧抽样表，分裂副本不计入。'
          '这项离线检查衡量抽样和排序，不能预言重新训练的成功率。\n')
    print('## 每次更新后第一千轮的变化\n')
    print('按开局时刻划窗。前三列覆盖率的差值以百分点计，表示全库最高分 1% 在各类失败中的覆盖变化。'
          '后两列为每万仿真步预计的失败局数变化和有效失败数变化。正值表示增多。\n')
    print('| 千轮 | 表的来源 | 全部失败 | 安全失败 | 纯超时 | 失败局数差 | 有效数差 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for w in brief:
        for m in METHODS:
            a,b,_=compare(w,m)
            cols=[100*(x-y) for x,y in zip(a['top1'],b['top1'],strict=True)]
            cols.extend(a['per_10k'][k]-b['per_10k'][k] for k in (0,3))
            print('| '+label(w)+' | '+LABEL[m]+' | '+' | '.join(pm(v) for v in cols)+' |')
    print('\n## 相同仿真步数下的预期数量\n')
    print('同一窗内固定均匀组的策略、局长和结局，按各表重新加权。每列为每万仿真步预计遇到的失败局数，'
          '括号内为按权重计算的有效失败数。上版与 58,000 轮为同一张表时两列相同。\n')
    print('| 千轮 | 表的来源 | 均匀 | 固定 58 千轮 | 上版 | 新版 | 新版安全失败 | 新版纯超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for w in z['windows']:
        if w['index']==0:
            continue
        for m in METHODS:
            a,b,c=compare(w,m)
            seq=[r['per_10k'] for r in (w['methods']['uniform'],c,b,a)]
            cols=[f'{v[0]:.3f} ({v[3]:.3f})' for v in seq]
            print('| '+label(w)+' | '+LABEL[m]+' | '+' | '.join(cols)+f' | {seq[-1][1]:.3f} | {seq[-1][2]:.3f} |')
    print('\n## 同一批训练失败的覆盖率\n')
    print('用五任务等权、任务内槽等概率的目标分布确定前 1% 和前 10%，同分边界平摊。'
          '各列分母是对应类别的总失败权重。均匀表全部同分，覆盖率分别为 1% 和 10%。\n')
    print('| 千轮 | 来源 | 使用的表，千轮 | 前 1% 全部 | 前 1% 安全 | 前 1% 超时 | 前 10% 全部 | 前 10% 安全 | 前 10% 超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for w in z['windows']:
        for m in METHODS:
            for j in range(w['index']+1):
                r=w['methods'].get(m+str(j))
                if r is not None:
                    print(f"| {label(w)} | {LABEL[m]} | {AGES[j]} | "+
                          ' | '.join(f'{v:.2%}' for v in [*r['top1'],*r['top10']])+' |')
    print('\n## 核对时间与抽签序号\n')
    print('所有训练从各自 58,000 轮模型重启，进程分别用相同的随机数流。'
          '只使用换表下一步起的开局，且每个进程都跳过两条建表线在该次更新时已经用掉的抽签序号。'
          '每个窗口结束前预留 350 步，保证超时和早停都有完整结局。表中开局与失败都是筛选后均匀 PPO 的实际次数。'
          '短窗口包含在对应完整窗口中，不可相加。\n')
    print('| 千轮 | 开局数 | 因抽签重叠跳过 | 安全失败 | 纯超时 | 总步数 |')
    print('|---|---:|---:|---:|---:|---:|')
    for w in z['windows']:
        count,safe,late=w['counts']
        drop=sum(v['dropped'] for v in w['ranks'])
        print(f"| {label(w)} | {count:,} | {drop:,} | {safe:,} | {late:,} | {w['steps']:,} |")
    print('\n记目标开局概率为 $p$，要比较的训练抽样表为 $q$，记录来自全库均匀抽样。'
          '对第 $i$ 局记 $a_i=Nq_i$、$b_i=Np_i$，$F_i$ 表示失败，$L_i$ 是实际步数。'
          '每万步预计失败数与按权重计算的有效失败数分别为\n')
    print(r'$$10^4\frac{\sum_i a_i F_i}{\sum_i a_i L_i},\qquad'
          r'10^4\frac{(\sum_i b_i F_i)^2}{(\sum_i b_i^2 F_i/a_i)(\sum_i a_i L_i)}.$$')
    print('\n有效数仅反映失败权重集中程度。训练中的观测和更新相互关联，不能把有效数当作独立样本数量。'
          '64,000 轮更新后还关了熵，跨窗口变化同时受策略与失败构成影响。这里没有使用五库评测局。\n')
    print('[汇总](future65.json) · [抽签与时间核对](grow_future.py) · [原始五千轮分析](UNIFORM_TRANSFER_CN.md)')


if __name__=='__main__':
    render(check(Path(sys.argv[1])))
