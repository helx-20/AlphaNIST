"""Measure actual starts, weighted steps, replacements and repeated failures in both global runs."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from fixed_five import TASKS
from five_banks import OFFICIAL


NAMES=['大齿轮','16 mm 方销','12 mm 方销','8 mm 圆销','RJ45']
ARMS={'control':'只重采初态','tree':'重采初态并分裂'}


def read(path):
    raw=path.read_bytes()
    return sha256(raw).hexdigest(),json.loads(raw)


def mass(bank,reference):
    n=np.array(bank['counts'])
    assert n.shape==(5,) and min(n)>0 and sum(n)==bank['unique']==bank['size']==262144
    assert bank['file']==reference['bank'] and reference['model']==bank['classifier']
    assert reference['size']==262144 and bank['overlap']==0 and bank['tasks']==list(TASKS)
    avg=np.array(reference['mean_score'])
    assert avg.shape==(5,) and np.isfinite(avg).all() and avg.min()>=0 and avg.max()<=1
    raw=n*avg
    assert raw.sum()>0
    equal=n/n.sum()
    tilt=raw/raw.sum()
    q=.5*(equal+tilt)
    np.testing.assert_allclose(q,reference['q'],rtol=0,atol=2.e-12)
    assert 0<reference['min_ratio']<=reference['max_ratio']<=.4*n.sum()/min(n)+1.e-10
    return dict(scores=avg.tolist(),uniform=equal.tolist(),risk=tilt.tolist(),proposal=q.tolist())


def transfers(arms):
    counts=np.zeros((5,6),dtype=np.int64)
    moves=np.zeros((5,5),dtype=np.int64)
    for r in arms:
        b=r['branches']
        v=np.asarray(b['directions'])
        c=np.asarray(b['by_task'])
        assert v.shape==(5,5) and c.shape==(5,6)
        assert c.dtype.kind in 'iu' and v.dtype.kind in 'iu' and c.min()>=0 and v.min()>=0
        eligible,selected,quad,repeat,copies,inner=c.T
        assert (selected>=quad+repeat).all() and (eligible>=selected).all()
        assert (copies==selected+2*quad).all() and (inner<=copies).all()
        assert np.array_equal(v.sum(1),copies)
        assert int(v.sum())==b['copies'] and int(v.sum()-v.trace())==b['cross_task']
        assert sum(b['discarded_position'])==b['copies'] and int(selected.sum())==b['events']
        counts+=c
        moves+=v
    outgoing=moves.sum(0)
    incoming=moves.sum(1)
    delta=incoming-outgoing
    assert delta.sum()==0
    return dict(eligible=counts[:,0].tolist(),selected=counts[:,1].tolist(),
                extra=incoming.tolist(),displaced=outgoing.tolist(),net=delta.tolist(),
                matrix=moves.tolist(),copies=int(moves.sum()),cross=int(moves.sum()-moves.trace()))


def traffic(arm,proof,steps):
    workers=proof['ranks']
    total=proof['total']
    assert [r['seed'] for r in workers]==[66,67]
    assert sum(t['steps'] for t in workers)==steps==total['steps']
    count=np.asarray(total['by_task'])
    weight=np.asarray(total['weighted_by_task'])
    assert count.shape==weight.shape==(5,4)
    assert np.array_equal(count,np.sum([r['by_task'] for r in workers],axis=0))
    np.testing.assert_allclose(weight,np.sum([r['weighted_by_task'] for r in workers],axis=0),rtol=0,atol=1.e-9)
    assert np.isfinite(weight).all() and weight.min()>=0
    assert count.sum(axis=0).tolist()==[total[k] for k in ('steps','completed','failed','safety')]
    assert sum(t['raw_failures'] for t in workers)==total['failed']==total['safety']+total['timeout']
    assert sum(t['unique_failed_starts'] for t in workers)==total['unique_failed_starts']
    assert all(0<r['unique_failed_starts']<=r['raw_failures'] for r in workers)
    starts=np.array(total['draws'])
    assert np.array_equal(starts,np.sum([r['draws'] for r in workers],axis=0))
    assert sum(t['total_draws'] for t in workers)==starts.sum()==total['completed']+8192
    adjusted=np.sum([r['weighted_draws'] for r in workers],axis=0)
    assert adjusted.shape==(5,) and adjusted.min()>0
    assert count[:,0].sum()==steps
    replacement=None
    if arm=='tree':
        replacement=transfers(workers)
        net=np.array(replacement['net'])
        assert total['failed']<=4*total['unique_failed_starts']
    else:
        assert arm=='control' and all(t['branches'] is None for t in workers)
        assert total['failed']==total['unique_failed_starts']
        net=np.zeros(5,dtype=int)
    # Every reset creates one live lane. Copies and displaced roots change that balance.
    active=starts+net-count[:,1]
    assert (active>=0).all() and active.sum()==8192
    for r in workers:
        a=np.array(r['draws'])-np.array(r['by_task'])[:,1]
        if arm=='tree':
            m=np.array(r['branches']['directions'])
            a+=m.sum(1)-m.sum(0)
        assert a.min()>=0 and a.sum()==4096
    m,w2=weight[:,0].sum(),weight[:,1].sum()
    assert abs(m-sum(t['mass'] for t in workers))<1.e-4
    assert m>0 and w2>0 and m*m/w2<=steps*(1+1.e-10)
    assert abs(w2-sum(r['mass']**2/r['train_step_ess'] for r in workers))<1.e-4
    def shares(v):
        return (v/v.sum()).tolist()
    return dict(starts=starts.tolist(),start_share=shares(starts),step_share=shares(count[:,0]),
                corrected_start=shares(adjusted),corrected_step=shares(weight[:,0]),
                last_active=active.tolist(),effective_step_fraction=float(m*m/(steps*w2)),
                failed=total['failed'],distinct=total['unique_failed_starts'],
                extra_failures=total['failed']-total['unique_failed_starts'],
                failed_per_10k=10000*total['failed']/steps,
                distinct_per_10k=10000*total['unique_failed_starts']/steps,transfers=replacement)


def audit(folder,n,group='pool'):
    assert n in (36,5000) and group in ('pool','flow')
    stamp,pair=read(folder/f'{group}Pair{n}.json')
    _,bank=read(folder/'poolCatalog62.json')
    assert pair['updates']==n and pair['steps']==n*8192*32
    scores=mass(bank,pair['reference'])
    data={}
    proof=[]
    for j,(key,tail) in enumerate(zip(ARMS,['plain','tree'],strict=True)):
        name=group.capitalize()+tail
        sha,v=read(folder/f'Search{name}S66U{n}.json')
        assert sha==pair['records'][j] and v['arm']==key and v['updates']==n
        assert v['solver_faults']==0 and v['entropy']==.006 and v['start']==OFFICIAL
        assert v['stem']==f'Search{name}S66U{n}'
        first={36:24,5000:4000}[n]
        plan=v['schedule']
        assert (plan['open'],plan['closed'],plan['change_before'])==(first,n-first,54001+first)
        assert v['initial_lr']==5.0625003495952114e-05
        assert v['total']==pair[key] and v['reference']==pair['reference']
        proof.append(v)
        data[key]=traffic(key,v,pair['steps'])
        if group=='flow':
            times=[512,1024] if n==36 else [64000,128000]
            assert [a['fit']['at'] for a in v['refresh']]==times
            series=[scores['proposal']]+[a['q'] for a in v['refresh']]
            for a in series:
                assert min(a)>0 and abs(sum(a)-1)<1.e-10
            assert v['refresh'][0]['fit']['current']==v['refresh'][1]['fit']['previous']
            versions=np.diff([[0,*r['versions'],r['total_draws']] for r in v['ranks']],axis=1)
            assert versions.shape==(2,3) and versions.min()>0
            assert versions.sum(1).tolist()==[r['total_draws'] for r in v['ranks']]
            data[key]['versions']=dict(draws=versions.sum(0).tolist(),proposal=series)
        else:
            assert 'refresh' not in v
    for a,b,m in zip(proof[0]['ranks'],proof[1]['ranks'],pair['shared_uniforms'],strict=True):
        assert all(a[k]==b[k] for k in ('material','initial','batch0','stream'))
        assert min(a['total_draws'],b['total_draws'])==m
    if group=='flow':
        assert pair['common_before_update']==[min(a['versions'][0],b['versions'][0])
            for a,b in zip(proof[0]['ranks'],proof[1]['ranks'],strict=True)]
    return dict(training=stamp,updates=n,steps=pair['steps'],tasks=list(TASKS),law=scores,**data)


def table(d):
    lines=['## 大库初态分配和中途复制','',
           '按槽等权的一半和按预测失败分数的一半组成实际的开局概率。'
           '下表的平均风险为各任务内的平均预测分数。风险部分按每项所有初态的分数之和在全库分配。','',
           '| 任务 | 库中占比 | 平均风险 | 风险部分占比 | 开局概率 | 只重采初态的实际占比 | 加分裂的实际占比 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for i,t in enumerate(NAMES):
        data=[d['law'][k][i] for k in ('uniform','scores','risk','proposal')]
        data+=[d[k]['start_share'][i] for k in ARMS]
        lines.append(f'| {t} | '+' | '.join(f'{v:.2%}' for v in data)+' |')
    lines+=['','### 相同仿真步数下的训练结果','',
            '| 方案 | 失败路径 | 至少有一次失败的开局 | 同开局重复失败 | 每万步失败路径 | 每万步失败开局 | 步权重有效样本量比例 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for k,t in ARMS.items():
        r=d[k]
        lines.append(f'| {t} | {r["failed"]:,} | {r["distinct"]:,} | {r["extra_failures"]:,} | '
                     f'{r["failed_per_10k"]:.3f} | {r["distinct_per_10k"]:.3f} | {r["effective_step_fraction"]:.2%} |')
    lines+=['','一次开局对应一次实际重置，重复抽到同一个槽仍算不同开局。'
            '该开局下至少一条路径失败就记为失败开局，其余失败路径另列。'
            '低分路径让位时截断，不计失败。步权重有效样本量比例用归一化前的权重计算 '
            r'$(\sum_i w_i)^2/(N\sum_i w_i^2)$，其中 $N$ 是总步数。此比例未考虑路径间的相关性。','',
            '| 任务 | 只重采时步数占比 | 加分裂后步数占比 | 只重采校正后 | 加分裂校正后 | 加分裂的校正开局占比 |',
            '|---|---:|---:|---:|---:|---:|']
    for i,t in enumerate(NAMES):
        parts=[d[k][f][i] for f in ('step_share','corrected_step') for k in ARMS]
        parts.append(d['tree']['corrected_start'][i])
        lines.append(f'| {t} | '+' | '.join(f'{v:.2%}' for v in parts)+' |')
    b=d['tree']['transfers']
    lines+=['',f'共生成 {b["copies"]:,} 个额外副本，其中 {b["cross"]:,} 个跨任务，占 {b["cross"]/b["copies"]:.2%}。'
            '以下每行是提供高风险状态的任务，每列是让出位置的原任务。净增位置为行和减列和。'
            '逐卡、逐任务核对了开局数加净增位置，等于结束局数加最后仍在执行的环境数。','',
            '| 副本来自 | '+' | '.join(NAMES)+' | 净增位置 |','|---|---:|---:|---:|---:|---:|---:|']
    for i,t in enumerate(NAMES):
        line=[t,*[format(x,',') for x in b['matrix'][i]],format(b['net'][i],'+,d')]
        lines.append('| '+' | '.join(line)+' |')
    return '\n'.join(lines)


if __name__=='__main__':
    assert len(sys.argv) in (3,4)
    d=audit(Path(__file__).parent,int(sys.argv[1]),*sys.argv[3:])
    if sys.argv[2]=='table':
        assert d['updates']==5000 and 'versions' not in d['control']
        print(table(d))
    else:
        assert sys.argv[2]=='data'
        print(json.dumps(d,indent=2,allow_nan=False))
