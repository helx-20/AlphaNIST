"""Check and present locked single-policy replications separately from model screening."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

from fixed_five import verify
from global_diversity import NAMES, TITLES
from replica_choice import check, CONTROL, OFFICIAL, SEED_PAIRS

AGES=(57000,58000,59000)
N=102400
STEPS=1310720000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(m,s,age=59000):
    return f'{m}s{s}u{age//1000}'


def signed(n):
    return '0' if n==0 else f'{n:+,d}'.replace('-','−')


def estimate(record,net):
    d=record['macro']
    a,b=d['interval']
    assert -100<=a<=b<=100 and isclose(d['pp'],net*100/N,abs_tol=1.e-10)
    return f'{d["pp"]:+.3f} [{a:+.3f}, {b:+.3f}]'.replace('-','−')


def exposure(t):
    a=t['training']
    assert len(a)==5 and all(len(v)==5 and all(x==int(x) and x>=0 for x in v) for v in a)
    assert all(0<=b<=n-c<=n<=w for w,n,c,b,_ in a)
    steps,n,clean,safety,_=map(int,map(sum,zip(*a,strict=True)))
    assert steps==(t['age']-54000)*8192*32 and 0<safety<=n-clean<=n<=steps
    return n,n-clean,safety,steps


def endpoint(report,selected,proof,r):
    d=report
    verify(d)
    assert d['parent']==OFFICIAL and d['round']==r and d['choice']==proof and d['machine']=='original'
    assert d['at']==59000 and d['selected']==selected and d['control']==CONTROL
    seeds=SEED_PAIRS[r-1]
    assert d['seeds']==list(seeds) and d['order']==[key(m,s) for s in seeds for m in (CONTROL,selected)]
    e=d['effect']
    assert e['reps']==5000 and len(e['pairs'])==2
    assert len(set(tuple(v['initial']) for v in d['training'].values()))==4
    for j,(s,pair) in enumerate(zip(seeds,e['pairs'],strict=True)):
        names=[key(m,s) for m in (CONTROL,selected)]
        x,y=[d['totals'][k] for k in names]
        assert [x['success'],y['success']]==[pair['control'],pair['candidate']]
        for k,m in zip(names,(CONTROL,selected),strict=True):
            total=d['totals'][k]
            t=d['training'][k]
            assert t['sha']==total['sha'] and t['method']==m and t['choice']==proof
            assert (t['round'],t['seed'],t['age'],t['parent'])==(r,s,59000,OFFICIAL)
            assert (t['entropy_on'],t['entropy_off'])==(4000,1000)
            assert exposure(t)[-1]==STEPS and 0<=total['by100']<=total['success']
            assert total['vs_start']==total['success']-100823 and total['vs_official59']==total['success']-100834
        net=pair['net']
        assert net==y['success']-x['success']==pair['won']-pair['lost']
        assert 0<=pair['won']<=min(y['success'],N-x['success'])
        assert 0<=pair['lost']<=min(x['success'],N-y['success'])
        assert [b-a for a,b in zip(x['by_task'],y['by_task'],strict=True)]==pair['by_task']
        assert [v['models'][names[1]]['success']-v['models'][names[0]]['success']
                for v in d['records']]==pair['by_bank']
        for z in ('safety','timeout'):
            assert sum(y[z])-sum(x[z])==d['change'][z][j]
        estimate(pair['ci'],net)
    assert sum(p['net'] for p in e['pairs'])/2==e['average']
    estimate(e['ci'],e['average'])
    passed=all(p['net']>0 for p in e['pairs']) and e['ci']['macro']['interval'][0]>0
    assert passed is d['passed'] is e['passed']
    return passed


def stable(d,st,report_digest):
    assert st['endpoint']==report_digest and st['selected']==d['selected'] and st['seeds']==d['seeds']
    assert tuple(st['ages'])==AGES and len(st['stages'])==2 and len(st['net'])==3
    for j,(age,q) in enumerate(zip(AGES,st['stages']+[d],strict=True)):
        order=[key(m,s,age) for s in d['seeds'] for m in (CONTROL,d['selected'])]
        assert q['at']==age and sorted(q['training'])==sorted(order)
        assert verify(dict(d,**q,order=order) if j<2 else d)==verify(d)
        v=q['totals']
        for name in order:
            t=q['training'][name]
            assert t['choice']==d['choice'] and t['age']==age and key(t['method'],t['seed'],age)==name
            assert t['sha']==v[name]['sha'] and t['parent']==OFFICIAL
            exposure(t)
        assert st['net'][j]==[v[order[i+1]]['success']-v[order[i]]['success'] for i in (0,2)]
    totals=[sum(col)/3 for col in zip(*st['net'],strict=True)]
    assert totals==st['total'] and isclose(sum(totals)/2,st['mean'],abs_tol=1.e-10)
    assert all(v>0 for v in totals) is st['consistently_positive']
    for name,n in zip(('first','second','mean'),[*totals,st['mean']],strict=True):
        estimate(st['intervals'][name],n)


def show(d,st):
    r=d['round']
    method=d['selected']
    e=d['effect']
    verdict='通过' if d['passed'] else '未通过'
    print(f'## 第 {r} 轮{verdict}\n')
    print(f'两对训练在第 59,000 轮平均相差 {e["average"]:+,.1f} 局，'
          f'成功率差为 {estimate(e["ci"],e["average"])} 个百分点。'
          '每对都要领先，且两对平均差值的区间下限要大于零。\n')
    print('| 训练种子 | 均匀 PPO | 入选方法 | 赢 | 输 | 净增 | 安全失败变化 | 纯超时变化 | 差值与 95% 区间（百分点） |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,(s,p) in enumerate(zip(d['seeds'],e['pairs'],strict=True)):
        print(f'| {s}/{s+1} | {p["control"]/N:.3%} | {p["candidate"]/N:.3%} | {p["won"]:,} | {p["lost"]:,} | '
              f'{signed(p["net"])} | {signed(d["change"]["safety"][i])} | {signed(d["change"]["timeout"][i])} | '
              f'{estimate(p["ci"],p["net"])} |')
    print('\n下表的任务列为入选方法相对同种子均匀 PPO 的成功局数差，最后两列改用官方模型作参照。\n')
    print('| 种子 | '+' | '.join(TITLES)+' | 相对官方起点 | 相对官方续训 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s,p in zip(d['seeds'],e['pairs'],strict=True):
        row=d['totals'][key(method,s)]
        print(f'| {s}/{s+1} | '+' | '.join(signed(v) for v in [*p['by_task'],row['vs_start'],row['vs_official59']])+' |')
    print('\n### 等步数下的训练采集量\n')
    print('| 种子 | 方法 | 结束路径 | 失败路径 | 其中安全失败 | 每万步失败 | 终点评测 100 步内成功 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k in d['order']:
        t=d['training'][k]
        n,f,b,steps=exposure(t)
        s=t['seed']
        print(f'| {s}/{s+1} | {NAMES[t["method"]]} | {n:,} | {f:,} | {b:,} | {f*10000/steps:.3f} | {d["totals"][k]["by100"]:,} |')
    print('\n每条训练 1,310,720,000 个仿真步。训练路径按终局原始计数，分裂后的多个分支可来自同一个开局。'
          '评测列的分母固定为 102,400 局。\n')
    links=[f'[终点明细](replicaRound{r}.json)']
    if st is not None:
        print('### 同一条训练的三个检查点\n')
        print('| 种子 | 57,000 净增 | 58,000 净增 | 59,000 净增 | 平均多成功 | 三点平均差与 95% 区间（百分点） |')
        print('|---|---:|---:|---:|---:|---:|')
        for j,k in enumerate(('first','second')):
            s=d['seeds'][j]
            t=st['total'][j]
            print(f'| {s}/{s+1} | '+' | '.join(signed(a[j]) for a in st['net'])+
                  f' | {t:+,.1f} | {estimate(st["intervals"][k],t)} |')
        flags=[str(s)+'/'+str(s+1) for s,n,p in zip(d['seeds'],st['total'],e['pairs'],strict=True)
               if (n>0)-(n<0)!=(p['net']>0)-(p['net']<0)]
        note='以下种子的三点均值与终点方向不一致，'+'、'.join(flags)+'。' if flags else '两对训练各自的三点均值与终点方向一致。'
        print(f'\n两对合并的三点平均差为 {estimate(st["intervals"]["mean"],st["mean"])} 个百分点。'
              f'{note}三点均值只检查稳定性。\n')
        links.append(f'[三点明细](replicaStability{r}.json)')
    print(' · '.join(links)+'\n')


def omit(reports):
    """Remove one whole training pair, test table or task at a time. No re-selection."""
    assert len(reports) in (1,2)
    seeds=[s for row in reports for s in row['seeds']]
    assert seeds==[s for p in SEED_PAIRS[:len(reports)] for s in p]
    rows=[p for d in reports for p in d['effect']['pairs']]
    k=len(rows)
    assert len(seeds)==k and len({d['selected'] for d in reports})==1
    total=sum(p['net'] for p in rows)
    size=k*N
    def series(net):
        assert sum(net)==total and len(net)>1 and size%len(net)==0
        kept=size-size//len(net)
        values=[100*(total-x)/kept for x in net]
        assert isclose(sum(values)/len(values),100*total/size,abs_tol=1.e-10)
        return values
    out=dict(pp=100*total/size,seeds=seeds,without_seed=series([p['net'] for p in rows]))
    for key in ('task','bank'):
        matrix=[p['by_'+key] for p in rows]
        assert all(len(v)==5 and sum(v)==p['net'] for v,p in zip(matrix,rows,strict=True))
        out['without_'+key]=series([sum(x) for x in zip(*matrix,strict=True)])
    return out


def sensitivity(reports):
    from fixed_five import SEEDS
    z=omit(reports)
    def fmt(x):
        return f'{x:+.4f}'.replace('-','−')
    print('## 逐一去掉一对训练、一张表或一个任务\n')
    print(f'本次完成的 {len(z["seeds"])} 对复核训练等权平均，终点差为 {fmt(z["pp"])} 个百分点。'
          '下表在其余数据上重新计算五库成功率差，去掉任务时其余四项各占四分之一。'
          '去掉测试表时，各任务保留相同的局数。所有比较都排除筛选训练。\n')
    print('| 去掉的单位 | 最小差，百分点 | 去掉哪一项时最小 | 最大差，百分点 | 去掉哪一项时最大 |')
    print('|---|---:|---|---:|---|')
    labels=[('训练种子对','seed',[f'{s}/{s+1}' for s in z['seeds']]),
            ('固定测试表','bank',list(map(str,SEEDS))),('任务','task',TITLES)]
    for title,key,items in labels:
        values=z['without_'+key]
        def name(v):
            return '、'.join(x for x,y in zip(items,values,strict=True) if y==v)
        a,b=min(values),max(values)
        print(f'| {title} | {fmt(a)} | {name(a)} | {fmt(b)} | {name(b)} |')
    print('\n这些范围只说明平均差值是否依赖某一项，并非置信区间。'
          '第二轮能否启动由第一轮决定。合并已完成的训练只作描述，不能替代两轮各自的判定。\n')


def render(folder,rounds,complete):
    assert 1<=rounds<=2 and 0<=complete<=rounds
    file=folder/'replicaChoice63.json'
    lock=json.loads(file.read_bytes())
    m=check(lock)
    tables=[]
    for r in range(1,rounds+1):
        assert not tables or tables[-1][0]['passed']
        f=folder/f'replicaRound{r}.json'
        d=json.loads(f.read_bytes())
        endpoint(d,m,digest(file),r)
        st=None
        if r<=complete:
            st=json.loads((folder/f'replicaStability{r}.json').read_bytes())
            stable(d,st,digest(f))
        tables.append((d,st))
    if not tables[-1][0]['passed']:
        result='未达到预定的换种子复现标准。'
    elif rounds==1:
        result='第一轮通过，尚需第二轮独立复核。'
    else:
        result='两轮均通过，在这套固定五库上换种子复现了相对均匀 PPO 的提升。'
    print('# 换训练种子复核全库重采样\n')
    print(f'入选方法为**{NAMES[m]}**。{result}\n')
    print(f'筛选训练 66/67 的第 59,000 轮相对均匀 PPO 净增 {signed(lock["margin"])} 局，仅用于锁定方法。'
          '下列每一对都重新从官方 54,000 轮训练。官方起点与持续开熵到 59,000 轮的成功局数分别为 100,823 和 100,834。'
          '每次只用单个策略，路由成绩单列。\n')
    for d,st in tables:
        show(d,st)
    sensitivity([d for d,_ in tables])
    print('每个模型在同一套固定五库上随机执行，五个任务各 20,480 局。'
          '同一轮内按表和任务分层，对 37,530 个初态槽共同配对重抽 5,000 次。'
          '区间覆盖这些检查点在固定评测条件下的波动，未包含重新训练的波动。'
          '测试表在筛选中用过，新种子只改变训练过程，无法据此推断在全新场景上的收益。\n')
    print('[预定规则](REPLICATION_CN.md) · [入选记录](replicaChoice63.json) · [重算](replica_suite.py)')


if __name__=='__main__':
    assert len(sys.argv)==4
    render(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
