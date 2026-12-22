"""Paired transitions among success, early or later safety failures and timeout."""
from pathlib import Path
import json
import sys

import numpy as np

from five import TASKS
from light_timing import changes
from search_scoring import SCREEN,batch
from state_risk import digest


LABELS=('clean','safety_through_five','later_safety','pure_timeout')


def outcomes(flags,length):
    assert flags.shape==(*length.shape,5) and np.isin(flags,[0,1]).all()
    assert length.dtype.kind in 'iu' and ((length>0)&(length<=375)).all()
    unsafe=flags[...,:3].any(-1)
    timeout=~unsafe&(flags[...,3]==0)
    assert (flags[...,4][timeout]==1).all() and (length[timeout]==375).all()
    return np.where(unsafe,1+(length>5),3*timeout)


def read(folder,stem,reference,key):
    path=folder/(stem+'.json')
    model=reference['models'][key]
    assert digest(path)==model['record']
    raw=json.loads(path.read_text())
    assert raw['bank']==reference['bank']==digest(folder/'bank.pt')
    rows=raw['trials']
    assert len(rows)==8
    for i,r in enumerate(rows):
        assert r['sha']==model['sha'] and r['excluded']==0 and r['factor']==.9
        assert r['seed']==reference['seed']+i and r['initial']==reference['initial'][i]
        assert r['lane']==list(range(2560))
    times=np.array([r['length'] for r in rows])
    flags=np.array([r['outcome'] for r in rows])
    y=batch(outcomes(flags,times))
    np.testing.assert_array_equal((y==0).sum(1),model['by_task'])
    np.testing.assert_array_equal(np.isin(y,[1,2]).sum(1),model['safety'])
    np.testing.assert_array_equal((y==3).sum(1),model['timeout'])
    return y,batch(times),batch([r['slots'] for r in rows])


def moves(a,b):
    """Rows are reference outcomes and columns are treatment outcomes."""
    assert a.shape==b.shape and a.dtype.kind in 'iu' and b.dtype.kind in 'iu'
    assert np.isin(a,range(4)).all() and np.isin(b,range(4)).all()
    m=np.bincount(4*a.flatten().astype(int)+b.flatten(),minlength=16).reshape(4,4)
    won,lost=m[1:,0].sum(),m[0,1:].sum()
    rescued=m[1:3,0].sum()
    regressed=m[0,1:3].sum()
    safe_to_late=m[1:3,3].sum()
    late_to_safe=m[3,1:3].sum()
    safety=rescued-regressed
    late=m[3,0]-m[0,3]
    assert safety+late==won-lost
    assert safety+safe_to_late-late_to_safe==np.isin(a,[1,2]).sum()-np.isin(b,[1,2]).sum()
    return dict(matrix=m.tolist(),won=int(won),lost=int(lost),net=int(won-lost),
                safety_to_clean=int(rescued),clean_to_safety=int(regressed),
                timeout_to_clean=int(m[3,0]),clean_to_timeout=int(m[0,3]),
                safety_to_timeout=int(safe_to_late),timeout_to_safety=int(late_to_safe))


def pair(a,b):
    left,x,slots=a
    right,y,other=b
    assert np.array_equal(slots,other)
    result=changes(x,y,left==0,right==0)
    for u,v,row in [(left,right,result['all']),*zip(left,right,result['tasks'].values(),strict=True)]:
        row.update(moves(u,v))
        assert row['matrix'][0][0]==row['both']
        endpoint=row['through']['375']
        assert endpoint['gained']==row['won'] and endpoint['lost']==row['lost']
    return result


def original_order(data):
    """Use the host and training code to identify the prespecified group."""
    import prior_study as prior
    import cap_study as capacity
    matches=[s for s in (prior,capacity) if data['code']==s.CODE]
    assert len(matches)==1 and data['host']=='original'
    spec=matches[0]
    assert data['baseline']==spec.BASELINE
    assert data['order']==list(spec.SLATE)==list(data['net'])
    return spec.SLATE


def run(root,path,*,screen_dir=None):
    data=json.loads(path.read_text())
    assert data['tasks']==list(TASKS)
    screen=data.get('selection_only',False)
    if screen:
        records=[data['evaluation']]
        assert records[0]['seed']==8741 and records[0]['bank']==SCREEN
        pairs=[('ordinary',k) for k in data['net']]
        if data.get('host')=='original':
            original_order(data)
            assert screen_dir is None
            folders=[root/'validation8741']
            stems={k:z['stem']+'-54000' for k,z in data['training'].items()}
            stems.update(start='valid-53000')
        elif 'order' in data:
            assert screen_dir is not None and digest(screen_dir/'bank.pt')==SCREEN
            assert list(data['net'])==data['order']
            folders=[screen_dir]
            stems={k:z['stem'] for k,z in data['training'].items()}
            stems.update(start='start')
        else:
            assert screen_dir is None
            folders=[root/'validation8741']
            stems={k:z['stem']+'-54000' for k,z in data['training'].items()}
            stems.update(start='valid-53000',ordinary_default='LongControlStableA-54000')
            pairs.append(('ordinary_default','ordinary'))
    else:
        records=data['evaluations']
        plan=data['plan']
        assert len(records)==4 and [v['seed'] for v in records]==plan['evaluation_seeds']
        folder=root/'search45'/f"wave{plan['wave']}"
        assert digest(folder/'choice.json')==data['lock']
        folders=[folder/str(v['seed']) for v in records]
        stems={k:k for k in ('start','c1','m1','c2','m2')}
        pairs=[('c1','m1'),('c2','m2')]
    values={}
    for k,stem in stems.items():
        parts=[read(f,stem,r,k) for f,r in zip(folders,records,strict=True)]
        values[k]=tuple(np.concatenate(cols,axis=1) for cols in zip(*parts,strict=True))
    result={}
    for i,(a,b) in enumerate(pairs):
        z=pair(values[a],values[b])
        allrow=z['all']
        if screen:
            expected=data['paired'][b+'_minus_'+a]
            assert (allrow['won'],allrow['lost'])==(expected['won'],expected['lost'])
        else:
            expected=data['result']['contrasts']['pair'+str(i+1)]
            assert allrow['net']==data['result']['net_success'][i]
            for k in ('won','lost'):
                assert allrow[k]==sum(v[i][k] for v in data['result']['switches'])
        for k,row in [('macro',allrow),*z['tasks'].items()]:
            assert abs(expected[k]['pp']-row['through']['375']['pp'])<1.e-10
        result[b+'_minus_'+a]=z
    baseline={k:pair(values['start'],v) for k,v in values.items() if k!='start'}
    return dict(source=digest(path),labels=list(LABELS),rows='reference',columns='candidate',
                trials=values['start'][0].size,pairs=result,vs_start=baseline)


if __name__=='__main__':
    assert len(sys.argv) in (3,4)
    folder=Path(sys.argv[3]) if len(sys.argv)==4 else None
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),screen_dir=folder),indent=2,allow_nan=False))
