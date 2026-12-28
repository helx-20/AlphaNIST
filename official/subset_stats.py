"""Joint, paired uncertainty for selected gradients, minibatches and restored PPO increments."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from subset_rows import report
import energy_stats
import balance_update_stats
from dense_meter_stats import summarize
from subset_config import CODES,METHODS,FORMAL,STATS_SEED as SEED,REPS as DRAW,TUNING


def cross_moments(off):
    sums=off.sum(0)
    n=len(off)
    keep=np.r_[n,np.full(n,n-1)].reshape(-1,1,1)
    return np.concatenate((sums[None],sums-off-off.swapaxes(1,2)))/(keep*(keep-1))


def quantities(gradient,update):
    values,details,missing=energy_stats.quantities(*gradient)
    labels=lambda k:k[:2].replace('E','X')+k[2:]
    rows={labels(k):v for k,v in values.items()}
    missing=[labels(k) for k in missing]
    raw,prod=summarize(*gradient[:2])
    sweep=raw[:,0]+energy_stats.means(gradient[2])[:,0]
    stat,post=balance_update_stats.measures(*update)
    # The original update code computes (2 vs 0), (2 vs 1), (1 vs 0).
    convert={'BC':'XC','BR':'XB','RC':'BC'}
    for k,v in stat.items():
        rows['adam_'+convert[k[:2]]+k[2:]]=v
    u=cross_moments(update[1])
    variance=balance_update_stats.allmeans(update[4])-np.diagonal(u,axis1=1,axis2=2)
    np.testing.assert_allclose(variance[0],post['variance'],rtol=1.e-9,atol=1.e-13)
    post['products']=u[0].tolist()
    for head,p,ref,pairs in [('',prod[:,0],sweep,((2,0),(2,1),(1,0))),
                             ('adam_',u,variance,((2,0),(2,1)))]:
        for a,b in pairs:
            stub=head+CODES[a]+CODES[b]+'_'
            if np.all(p[:,b,b]>0):
                ratio=p[:,a,b]/p[:,b,b]
                orth=p[:,a,a]-p[:,a,b]*ratio
                if head:
                    rows[stub+'projection']=100*(ratio-1)
                else:
                    np.testing.assert_allclose(rows[stub+'projection'],100*(ratio-1))
                rows[stub+'orthogonal']=100*orth/ref[:,b]
            else:
                if head:
                    missing.append(stub+'projection')
                missing.append(stub+'orthogonal')
    assert len(rows)+len(missing)==44
    return rows,dict(gradient=details,update=post),missing


def passed(table):
    def beating(prefix,margin):
        return all(table[prefix+k]['hi']<margin for k in ('variance','mse'))
    def aligned(prefix):
        return prefix+'projection' in table and table[prefix+'projection']['lo']> -10.
    sweep=beating('XC_sweep_',-50.)
    mini=beating('XC_mini_',-50.)
    below=table['XB_mini_mse']['hi']<0.
    bound=table['XC_bound']['hi']<5.
    check=aligned('XC_') and bound
    post=lambda margin:all(beating('adam_X'+c+'_',margin) for c in 'CB')
    good=sweep and mini and below
    return dict(sweep=sweep,mini=mini,below_balance=below,both=good,bound=bound,
                projection=aligned('XC_'),update=post(0.),update_half=post(-50.),
                update_projection=aligned('adam_XC_'),
                candidate=good and check and post(0.) and aligned('adam_XC_'))


def summary(gradient,update,draws=DRAW):
    values,pieces,missing=quantities(gradient,update)
    full,*deleted=np.stack(list(values.values()),axis=1)
    leave=np.asarray(deleted)
    n=len(leave)
    assert n>=4 and np.isfinite(full).all() and np.isfinite(leave).all()
    z=-(n-1)*(leave-leave.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(SEED).standard_normal((draws,n))
    c=float(np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95))
    table={k:dict(point=float(x),se=float(s),lo=float(x-c*s),hi=float(x+c*s))
           for k,x,s in zip(values,full,se,strict=True)}
    return dict(critical=c,seed=SEED,draws=draws,n=n,rows=table,missing=missing,
                pieces=pieces,passed=passed(table))


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    assert data['part']=='formal' and data['methods']==list(METHODS)
    rows=data['rows']
    assert [v['index'] for v in rows]==list(FORMAL)
    gradient=[np.stack([v[k] for v in rows]) for k in ('self','other','within','shuffle')]
    update=[np.stack([v['updates'][k] for v in rows]) for k in ('self','other')]
    update.extend(np.stack([v[k] for v in rows]) for k in ('order','dispersion','second'))
    result=summary(gradient,update)
    cards=[c for r in rows for c in r['cards']]
    assert all(c['selection']['settings']==TUNING for c in cards)
    count=np.sum([[x['count'] for x in v['coverage']] for v in cards],axis=0)
    fail=np.sum([[x['failed'] for x in v['coverage']] for v in cards],axis=0)
    weight=np.sum([[x['mass'] for x in v['coverage']] for v in cards],axis=0)
    energy=np.sum([[x['energy'] for x in v['coverage']] for v in cards],axis=0)
    k=np.arange(5)
    assert count.sum()==k@count==len(cards)*4*4096
    assert fail.sum()==k@fail.sum(1)==sum(x['failed'] for x in cards)
    groups=[g for v in cards for g in v['selection']['groups']]
    np.testing.assert_allclose(energy.sum(),sum(g['original_energy'] for g in groups),rtol=1.e-10)
    np.testing.assert_allclose(k@energy,sum(g['final_energy'] for g in groups),rtol=1.e-10)
    before,after=np.asarray([[g[h] for g in groups] for h in ('before','after')])
    assert np.all(abs(after-before)<=.01000001*before)
    np.testing.assert_allclose(before[:,0].sum(),weight.sum(),rtol=1.e-10)
    np.testing.assert_allclose(after[:,0].sum(),k@weight.sum(1),rtol=1.e-10)
    trace=np.asarray([c['selection']['trace'] for c in cards]).sum(0)
    totals=[np.sum([line['account'] for c in cards for line in c['entries'][m]],0) for m in METHODS]
    audit=dict(account=report(totals),before=before.sum(0).tolist(),after=after.sum(0).tolist(),trace=trace.tolist(),
               settings=TUNING,count=count.tolist(),failed=fail.tolist(),mass=weight.tolist(),energy=energy.tolist(),
               average_replaced=float(np.mean([g['replaced'] for g in groups])),
               power_fraction=float(k@energy/energy.sum()),
               peak_grad_gap=max(z['relative_sweep'] for c in cards for m in c['entries'].values() for z in m))
    return dict(source=sha256(raw).hexdigest(),actor=data['actor'],codes=CODES,audit=audit,**result)


if __name__=='__main__':
    result=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
        f.write('\n')
    print(result['critical'],result['passed'])
    for k,x in result['rows'].items():
        print(k,*(round(x[h],4) for h in ('point','lo','hi')))
