"""Do any of the six fixed action-level triggers reach enough old failures to attain 99.9%?"""
import json,sys
from pathlib import Path
import numpy as np
from bridge_gate import levels
from bridge_rules import DEV,STAGE,ORIGINAL,TEST,RISK,RATES,location,digest
from bridge_read import load_verified
from bridge_note import CARDS,TASKS,N,row,table,rate


def leads(y,length,scores,level):
    assert y.shape==length.shape and np.isin(y,[0,1,2]).all()
    assert length.dtype.kind in 'iu' and length.min()>=1 and length.max()<=375
    assert scores.dtype==np.float32 and scores.shape==(length.sum(),) and np.isfinite(scores).all()
    edges=length.cumsum()
    starts=edges-length
    hit=scores>level
    idx=np.minimum.reduceat(np.where(hit,np.arange(len(scores)),len(scores)),starts)
    active=idx<len(scores)
    assert np.array_equal(active,np.maximum.reduceat(scores,starts)>level)
    lead=np.where(active,edges-idx,0)
    assert ((lead>=0)&(lead<=length)).all()
    count=np.add.reduceat(hit.astype(np.int32),starts)
    assert np.array_equal(count>0,active) and (lead>=count).all()
    return lead,count


def collect(y,length,scores,level):
    left,count=leads(y,length,scores,level)
    # Each row is a task. Columns are steps including the current action or the no-trigger bin.
    task=np.arange(len(y))//512%5
    group=np.searchsorted([0,1,4,8,32],left,side='left')
    bins=np.bincount(18*task+6*y+group,minlength=90).reshape(5,3,6)
    assert len(y)==20480 and (bins.sum((1,2))==4096).all()
    actions=np.bincount(task,weights=length).astype(np.int64)
    hits=np.bincount(task,weights=count).astype(np.int64)
    assert np.array_equal(bins[:,0,:].sum(1),np.bincount(task,weights=y==0))
    assert np.array_equal(bins[:,:,1:].sum((1,2)),np.bincount(task,weights=left>0))
    return bins,actions,hits


def reference(root):
    p=root/STAGE/'grid.json'
    g=json.loads(p.read_bytes())
    assert g['dev']==list(DEV) and g['risk']==RISK and g['old']==ORIGINAL and g['rates']==list(RATES)
    assert g['cards']==CARDS[:2]
    grid=[load_verified(root,'base','old',s,c) for s,c in zip(DEV,g['cards'],strict=True)]
    assert [e[0] for e in grid]==g['results']
    for k,v in levels(np.concatenate([x['scores'] for _,x in grid])).items():assert g[k]==v
    parts=[]
    for seed,card in zip(TEST,CARDS[2:],strict=True):
        record,arrays=load_verified(root,'base','old',seed,card)
        folder=location(root,'base','old',seed,card)
        doc=json.loads((folder/'trials.json').read_bytes())
        lengths=np.concatenate([t['length'] for t in doc['trials']])
        assert record['spec']['factor']==.4 and lengths.sum()==record['actions']
        assert record['spec']['card']==card and record['spec']['seed']==seed
        bins,actions,hits=map(np.stack,zip(*(collect(arrays['y'],lengths,arrays['scores'],k) for k in g['levels'])))
        assert (bins.sum(3)==bins[0].sum(2)).all() and (actions==actions[0]).all()
        assert (np.diff(bins[:,:,:,0],axis=0)<=0).all() and (np.diff(hits,axis=0)>=0).all()
        assert bins[0].sum((0,2)).tolist()==record['counts']
        parts.append(dict(seed=seed,card=card,sha=record['sha'],bins=bins.tolist(),
                          actions=actions[0].tolist(),hits=hits.tolist()))
    return dict(parts=parts,grid=digest(p),thresholds=g['levels'],rates=g['rates'],old=ORIGINAL,risk=RISK,
                dimensions=['level','task','success/unsafe/timeout','never/1/2-4/5-8/9-32/33+'])


def summary(d):
    assert d['rates']==list(RATES) and d['old']==ORIGINAL and d['risk']==RISK
    assert [(r['seed'],r['card']) for r in d['parts']]==list(zip(TEST,CARDS[2:]))
    bins=np.asarray([r['bins'] for r in d['parts']])
    assert bins.shape==(5,6,5,3,6) and (bins.sum((3,4))==4096).all()
    assert (bins>=0).all() and (bins.sum(4)==bins[:,:1].sum(4)).all()
    t=bins.sum((0,2))
    n=int(t[0,0].sum())
    f=N-n
    hits=np.sum([r['hits'] for r in d['parts']],axis=(0,2))
    actions=int(np.sum([r['actions'] for r in d['parts']]))
    assert int(t[0].sum())==N and len(hits)==6
    miss=t[:,1:,0].sum(1)
    need=f-N//1000
    print('# 四成噪声下，起点模型失败前有多少机会切换？\n')
    print(f'同卡重测 113,000 轮起点模型，五库共 {N:,} 局，失败 {f:,} 局，成功率 {rate(n)}。要达到 99.9%，最多允许 102 次失败，需净挽回 {max(0,need)} 局。')
    if need>0:
        possible=np.flatnonzero(miss<=N//1000)
        if len(possible):
            i=int(possible[0])
            print(f'\n六档中，按过线动作从少到多看，第一档覆盖足够失败的阈值为 {d["thresholds"][i]:.6f}。原模型的 {f-miss[i]} 次失败和 {n-t[i,0,0]:,} 次成功曾过线。即使一局成功也不丢，需救回其中 {rate(need,f-miss[i])} 的失败。')
        else:
            print('\n六档都无法覆盖足够多的原失败。')
    print('\n这个上限有一个前提。若在首次切换前原策略和混合策略的仿真轨迹逐步相同，原轨迹从未过线的试次结局不会改变。把所有过线的失败都变成成功，并假设没有新增失败，就得到理想上限。同卡仿真仍可能漂移，实际评测会另列未接管却改变成败的试次。')
    print('\n## 有多少试次受到影响？\n')
    table('关键度阈值','过线动作占比','过线成功局','过线失败局','失败覆盖','未过线失败','理想成功率上限','至少需救回')
    def num(x):return f'{int(x):,}'
    for i,k in enumerate(d['thresholds']):
        m=int(miss[i])
        req='覆盖不足' if m>N//1000 else rate(max(0,need),f-m) if f>m else '—'
        row(f'{k:.6f}',rate(hits[i],actions),num(n-t[i,0,0]),num(f-m),rate(f-m,f) if f else '—',num(m),rate(N-m),req)
    print('\n最后一列是没有新增失败时，需挽回的局数占该档过线失败局的比例。过线动作占比以原模型全部动作作分母。每次动作前严格超过阈值就记作过线。不同阈值的试次范围互相包含，不能相加。')
    print('\n## 首次过线时离失败还有几步？\n')
    table('阈值','从未过线','只剩 1 步','2–4 步','5–8 步','9–32 步','至少 33 步')
    for i,k in enumerate(d['thresholds']):
        q=t[i,1:].sum(0)
        assert q.sum()==f
        row(f'{k:.6f}',*map(num,q))
    print('\n步数包含当前即将执行的动作。只剩 1 步表示第一次过线发生在失败动作之前，仍有一次改动作的机会。提前过线只说明有机会介入，不保证该动作能避免失败。')
    print('\n## 哪些失败从未触发切换？\n')
    table('阈值',*TASKS,'安全失败','纯超时')
    by=bins.sum(0)
    row('全部原失败',*map(num,by[0,:,1:].sum((1,2))),*map(num,t[0,1:].sum(1)))
    for i,k in enumerate(d['thresholds']):
        row(f'{k:.6f}',*map(num,by[i,:,1:,0].sum(1)),*map(num,t[i,1:,0]))
    print('\n每行前五列按任务拆分，最后两列按失败类型拆分，两种口径各自相加都等于该行总数。六个阈值只由两份独立验证库确定。这张表事后解释测试覆盖，未用于选择阈值、训练样本或改动判断规则。')


if __name__=='__main__':
    if sys.argv[1]=='record':
        print(json.dumps(reference(Path(sys.argv[2])),sort_keys=True,allow_nan=False))
    elif sys.argv[1]=='report':
        summary(json.loads((Path(sys.argv[2])/'bridgeSpan143.json').read_bytes()))
    else:raise ValueError('record or report')
