"""Training-only concentration of safety terminations, with matched PPO slots."""
import json
from pathlib import Path
import sys

import numpy as np

from five import TASKS
from risk_coverage import FIELDS
from start_groups import TAGS,training
from state_risk import digest,load


def count_by_slot(rows,cells):
    """Use the realized loss coefficient, one contribution per safety terminal."""
    n=len(cells)
    assert rows.ndim==2 and rows.shape[1]==len(FIELDS) and np.isfinite(rows).all()
    index,root,slot,bad,raw,w,reps=rows.T
    assert np.all((index>=root//4096*4096)&(root>=0))
    assert np.all((rows[:,:3]%1)==0) and np.all((slot>=0)&(slot<n))
    # Under the full loss the parallel draw count is only a diagnostic.
    assert np.isin(bad,[0,1]).all() and np.all((raw>0)&(w>0)&(reps>=0)&(reps%1==0))
    _,at,inv=np.unique(root,return_index=True,return_inverse=True)
    assert np.array_equal(slot[at[inv]],slot)
    take=bad==1
    ids=slot[take].astype(int)
    _,first=np.unique(root[take],return_index=True)
    return dict(safety=np.bincount(ids,minlength=n),
                roots=np.bincount(ids[first],minlength=n),
                mass=np.bincount(ids,weights=w[take].astype(np.float32),minlength=n))


def collect(base,report):
    training(base,report)
    folder=base/'search'/report['stem']
    fields=[]
    for rank in report['ranks']:
        s=rank['seed']
        suffix=f"{report['arm']}-{s}.pt"
        record=load(folder/suffix)['slots']
        cells=record['cells'].numpy()
        assert len(cells)==8192
        charges=count_by_slot(load(folder/('coverage-'+suffix))['rows'].numpy(),cells)
        steps,done,failed,safety=record['counts'].numpy().sum(0)[:,:4].T
        assert np.array_equal(charges['safety'],safety) and np.all(safety<=failed)
        fields.append(dict(**charges,steps=steps,done=done,timeout=failed-safety))
    data={k:np.concatenate([x[k] for x in fields]) for k in fields[0]}
    bill=report['coefficients']['safety']
    assert data['safety'].sum()==bill['events'] and data['roots'].sum()==bill['roots']
    np.testing.assert_allclose(data['mass'].sum(),bill['mass'],rtol=1.e-10)
    return data


def totals(data,ids):
    result={k:(float(v[ids].sum()) if k=='mass' else int(v[ids].sum())) for k,v in data.items()}
    assert result['roots']<=result['safety']<=result['done']-result['timeout']
    return result


def compare(c,m,limits=(3,16,164,1638)):
    """Identical slot subsets on both arms. Also reverse the ranking arm."""
    n=len(m['safety'])
    assert set(c)==set(m) and all(len(x)==n for z in (c,m) for x in z.values())
    def row(ids):
        a,b=totals(c,ids),totals(m,ids)
        return dict(control=a,method=b,change={k:b[k]-a[k] for k in a})
    result=dict(all_slots=row(slice(None)))
    for name,data in [('method',m),('control',c)]:
        order=np.argsort(-data['safety'],kind='stable')
        assert 0<min(limits)<=max(limits)<=n
        def subtotal(k):
            raw=data['safety']
            cutoff=raw[order[k-1]]
            high=raw>cutoff
            gain=m['safety']-c['safety']
            fixed=int(gain[high].sum())
            ties=np.sort(gain[raw==cutoff])
            take=k-int(high.sum())
            assert 0<take<=len(ties)
            bounds=[fixed+int(ties[:take].sum()),fixed+int(ties[-take:].sum())]
            group=row(order[:k])
            assert bounds[0]<=group['change']['safety']<=bounds[1]
            return dict(n=k,**group,cutoff=int(cutoff),ties=len(ties),take=take,
                        net_safety_tie_bounds=bounds)
        result[name]=dict(top=[subtotal(k) for k in limits],
                          leading=[dict(index=int(i),**row([i])) for i in order[:3]])
    return result


def run(root,proof):
    data=json.loads(proof.read_bytes())
    assert data['plan']['wave']==7 and data['plan']['method']=='blendhigh'
    out=[]
    base=root/'target20'
    for j in (1,2):
        a,b=(data['training'][k+str(j)] for k in ('c','m'))
        cells=[]
        for x,y in zip(a['ranks'],b['ranks'],strict=True):
            assert all(x[k]==y[k] for k in ['seed','bank','material','initial'])
            cells.extend(load(base/'search'/a['stem']/f"catalog-{x['seed']}.pt")['cells'].tolist())
        row=compare(collect(base,a),collect(base,b))
        for name in ('method','control'):
            for lead in row[name]['leading']:
                idx=lead.pop('index')
                rank,slot=divmod(idx,8192)
                group,task=divmod(cells[idx],5)
                lead.update(seed=a['ranks'][rank]['seed'],slot=slot,task=TASKS[task],start=TAGS[group])
        out.append(dict(workers=[v['seed'] for v in a['ranks']],**row))
    return dict(proof=digest(proof),ranking='raw safety terminations descending, worker then slot ascending',
                post_hoc=True,training_only=True,pairs=out)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,indent=2))
