"""Descriptive accounting by the initial-state families in the NIST benchmark."""
from pathlib import Path
import json
import sys

import numpy as np

from five import TASKS
from risk_coverage import FIELDS
from search_scoring import SCREEN
from state_risk import digest,load
from tree_slots import SLOT_FIELDS


TAGS=('start_random','start_assembled','start_near_assembled','start_pick',
      'grasped_near_goal','start_grasped','start_near_grasped')
CELLS=35
N=4096


def group(key,amount=None):
    key=np.asarray(key)
    assert key.ndim==1 and key.dtype.kind in 'iu' and ((key>=0)&(key<CELLS)).all()
    return np.bincount(key,weights=amount,minlength=CELLS)


def charges(rows,cells):
    """Roots are local to a rank. Sum each root before squaring, within rank."""
    j,r,s,safe,_,w,_=rows.T
    assert np.isfinite(rows).all() and (w>0).all() and np.isin(safe,[0,1]).all()
    assert ((rows[:,:3]%1)==0).all() and ((s>=0)&(s<len(cells))).all()
    age=(j//N-r//N+1).astype(int)
    assert np.all((age>=1)&(age<=350)) and np.all((safe==1)|(age==350))
    cell=cells[s.astype(int)]
    _,first,inv=np.unique(r,return_index=True,return_inverse=True)
    # Failures of one draw may differ in cause, but must share the initial slot.
    assert np.array_equal(s[first[inv]],s)
    # The learner casts its normalized float64 ledger to the policy's float32 dtype.
    mass=np.bincount(inv,weights=w.astype(np.float32).astype(np.float64))
    return dict(failed=group(cell),safety=group(cell,safe),early=group(cell,age<=5),
                roots=group(cell[first]),mass=group(cell[first],mass),square=group(cell[first],mass**2))


def reduce_cells(fields):
    assert all(row.shape==(CELLS,) and np.isfinite(row).all() and (row>=0).all()
               for row in fields.values())
    def one(index):
        v={k:(float(a[index].sum()) if k in ('mass','square') else int(a[index].sum()))
           for k,a in fields.items()}
        v['timeout']=v['failed']-v['safety']
        assert v['early']<=v['safety']<=v['failed']<=v['done']
        if 'roots' in v:
            v['ess']=v['mass']**2/v['square'] if v['square'] else 0.
            assert v['ess']<=v['roots']+1.e-6 and v['roots']<=v['failed']
        return v
    return dict(all=one(slice(None)),by_tag=[one(slice(i*5,(i+1)*5)) for i in range(7)],
                cells=[one(slice(i,i+1)) for i in range(CELLS)])


def actual_starts(cells,issued,roots,discard,tail,ends,audit):
    """Count a root exactly once even when its leaves end out of order."""
    drop=discard[:,1]
    names=ends[:,2]
    for idx in (drop,tail,names):
        assert idx.ndim==1 and idx.dtype.kind in 'iu' and ((idx>=0)&(idx<len(cells))).all()
    replaced=group(cells[drop])
    unused=group(cells[tail])
    starts=issued-replaced-unused
    assert (starts>=roots).all()
    assert starts.sum()==audit['starts'] and replaced.sum()==audit['copies']
    assert unused.sum()==audit['final_unused']
    _,first,inv=np.unique(ends[:,1],return_index=True,return_inverse=True)
    assert np.array_equal(names[first[inv]],names)
    np.testing.assert_array_equal(group(cells[names[first]]),starts)
    return dict(replaced=replaced,tail=unused,starts=starts)


def training(target,ref):
    folder=target/'search'/ref['stem'] if 'stem' in ref else target/'longRun'
    fields={}
    for rank,meta in enumerate(ref['ranks']):
        s=meta['seed']
        name=f"{ref['arm']}-{s}.pt"
        assert digest(folder/name)==meta['record']
        assert digest(folder/('coverage-'+name))==meta['coverage']
        assert digest(folder/f'catalog-{s}.pt')==meta['bank']
        a=load(folder/name)
        b=load(folder/('coverage-'+name))
        c=load(folder/f'catalog-{s}.pt')
        v=a['slots']
        assert a['ticks']==b['ticks']==ref['updates']*32 and a['seed']==s
        assert b['fields']==list(FIELDS) and b['loss'] and b['n']==N
        assert v['fields']==list(SLOT_FIELDS) and v['tags']==list(TAGS)
        cells=c['cells'].long().numpy()
        assert np.array_equal(cells,v['cells'].numpy())
        counts=v['counts'].numpy().sum(0)
        record=charges(b['rows'].numpy(),cells)
        for k,field in [('failed','failed'),('safety','safety'),('early','failed_in_five')]:
            np.testing.assert_array_equal(record[k],group(cells,counts[:,SLOT_FIELDS.index(field)]))
        record.update(steps=group(cells,counts[:,0]),done=group(cells,counts[:,1]),
                      issued=group(cells,a['draws'].numpy()))
        assert record['issued'].sum()==meta['draws']
        if ref.get('name')=='score':
            path=folder/f"tree-{ref['updates']}-{rank}.pt"
            assert digest(path)==meta['split']
            branches=load(path)
            record.update(actual_starts(cells,record['issued'],record['roots'],
                                       branches['discarded'].numpy(),branches['tail'].numpy(),
                                       branches['ends'].numpy(),meta['forks']))
        for k,x in record.items():
            fields[k]=fields.get(k,0)+x
    result=reduce_cells(fields)
    z=result['all']
    for k in ('steps','done','failed','safety','timeout'):
        assert ref['total'][k]==z[k]
    bill=ref['coefficients']['any']
    assert bill['roots']==z['roots']
    for k,col in [('mass','mass'),('square','root_sq'),('ess','root_ess')]:
        np.testing.assert_allclose(z[k],bill[col],atol=1.e-8,rtol=1.e-10)
    return result


def validation(folder,models):
    """All trial labels and denominators are retained, including first-action failures."""
    b=folder/'bank.pt'
    assert digest(b)==SCREEN
    bank=load(b)
    assert bank['info']['tags']==list(TAGS) and bank['info']['tasks']==list(TASKS)
    start=None
    out={}
    previous={}
    for k,(name,rec) in models.items():
        path=folder/(name+'.json')
        assert path.name==name+'.json' and digest(path)==rec['record']
        d=json.loads(path.read_text())
        assert d['bank']==SCREEN
        rows=d['trials']
        assert len(rows)==8 and all(r['excluded']==0 and r['factor']==.9 for r in rows)
        signature=[(v['initial'],v['seed'],v['lane'],v['slots'],v['task'],v['tag']) for v in rows]
        if start is None:
            start=signature
        assert signature==start
        get=lambda field:np.concatenate([r[field] for r in rows])
        cell=bank['cells'].long().numpy()[get('slots')]
        np.testing.assert_array_equal(cell//5,get('tag'))
        np.testing.assert_array_equal(cell%5,np.tile(np.repeat(np.arange(5),512),8))
        f=get('outcome')
        length=get('length')
        assert f.shape==(20480,5) and np.isin(f,[0,1]).all()
        assert ((length>0)&(length<=375)).all()
        unsafe=f[:,:3].any(1)
        fail=unsafe|(f[:,3]==0)
        assert np.all(length[fail&~unsafe]==375)
        counts=dict(done=group(cell),failed=group(cell,fail),safety=group(cell,unsafe),
                    first=group(cell,unsafe&(length==1)),early=group(cell,unsafe&(length<=5)))
        for other,ref in previous.items():
            counts['won_vs_'+other]=group(cell,(~fail)&ref)
            counts['lost_vs_'+other]=group(cell,fail&(~ref))
        previous[k]=fail
        out[k]=reduce_cells(counts)
        z=out[k]['all']
        assert z['done']==20480 and z['failed']==20480-rec['success']
        assert z['safety']==sum(rec['safety']) and z['timeout']==sum(rec['timeout'])
        np.testing.assert_array_equal(counts['failed'].reshape(7,5).sum(0),4096-np.asarray(rec['by_task']))
    return out


def run(root,mode):
    assert mode in ('long','searchScreen','historyScreen','scoreScreen')
    here=Path(__file__).parent
    def get(name):
        return json.loads((here/(name+'.json')).read_text())
    if mode=='long':
        d=get('longCurve')
        p=get('longTraining')
        assert d['bank']==p['bank']==SCREEN and len(d['compared'])==6
        models={}
        trained={}
        for k,key in [('start','start'),('ordinary','control6'),('split','tree6')]:
            m=d['models'][key]
            models[k]=(m['key'],m)
            if k!='start':
                seg=p['training'][key[:-1]]['segments']
                assert len(seg)==1
                trained[k]=seg[0]
                assert m['telemetry']==trained[k]['model']
        sources=['longCurve','longTraining']
    else:
        d=get(mode)
        assert d['selection_only'] and d['evaluation']['bank']==SCREEN
        trained=d['training']
        m=d['evaluation']['models']
        models={'start':('valid-53000',m['start'])}
        for k,r in trained.items():
            assert r['model']['sha']==m[k]['sha'] and r['updates']==1000
            models[k]=(r['stem']+'-54000',m[k])
        sources=[mode]
    assert list(trained)[0]=='ordinary'
    tr={k:training(root/'target20',r) for k,r in trained.items()}
    ev=validation(root/'validation8741',models)
    for k in tr:
        if k=='ordinary':
            continue
        for t,b in zip(ev[k]['cells'],ev['ordinary']['cells'],strict=True):
            assert t['done']==b['done'] and b['failed']-t['failed']==t['won_vs_ordinary']-t['lost_vs_ordinary']
    result=dict(source={s:digest(here/(s+'.json')) for s in sources},bank=SCREEN,
                tasks=list(TASKS),tags=list(TAGS),order='tag * 5 + task',
                training=tr,validation=ev)
    if mode!='long':
        from fixed_slots import run as fixed
        result['fixed_slots']=fixed(root/'target20',trained)
    return result


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
