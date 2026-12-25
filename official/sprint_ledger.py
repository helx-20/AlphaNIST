"""Account for actual PPO steps, sibling outcomes and the price of unused opportunities."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import renew_traffic as traffic
import renew_gate as gate
import renew_binary as binary
from renew_time import read_log

METHODS={'plain':'SearchGrowplain','price':'RenewPrice','sprint':'RenewSprint'}
PARENT='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
OLD='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
NEW='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
CENTER='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'
AGES=((0,1),(8,32),(32,64),(64,96),(96,129))


def config(folder,pin):
    f=folder/'sprint.json'
    assert traffic.digest(f)==pin
    v=json.loads(f.read_bytes())
    assert v['train'] is True and v['source']=='new8' and v['scorer']==NEW and v['age']==8
    assert v['limit'] in (5,10,20,40) and v['limit']*4==v['frozen']*5
    return v


def audit(x,key,first,n,cap):
    assert first in (74,76) and n in (36,4000)
    assert x['start']==x['parent'] and x['updates']==x['entropy_on']==n
    assert x['age']==(72000 if first==74 else 76000)+n and x['entropy_off']==0
    assert not x['solver_faults'] and [t['seed'] for t in x['ranks']]==[first,first+1]
    if first==74:
        assert x['start']==PARENT
    if key=='plain':
        assert x['arm']=='control'
    else:
        assert key in ('price','sprint') and x['arm']=='tree' and x['rule']=='price'
        assert x['center']==CENTER and x['fit']==(OLD if key=='price' else NEW)
        assert x['limit']==(20 if key=='price' else cap)


def parents(previous,data):
    assert previous['age']==76000 and previous['start']==PARENT
    assert data['start']==previous['model']['sha']
    assert data['initial_lr']==previous['lr']
    assert data['reference']['model']==previous['changes'][-1]['network']
    assert data['reference']['q']==previous['refresh'][-1]['q']
    assert all(data[k]==previous[k] for k in ('sim','bank','arm'))


def check(result,tags):
    n=result['updates']
    first=result['seed']
    assert result['traffic']['complete_margin']==342 and result['binary']['margin']==350
    assert list(result['traffic']['groups'])==list(result['binary']['groups'])==list(METHODS)
    assert set(result['gate']['groups'])=={'price','sprint'}
    for k,data in tags.items():
        audit(data,k,first,n,result['limit'])
        a=result['traffic']['groups'][k]
        b=result['binary']['groups'][k]
        assert a['receipt']==b['proof']==result['receipts'][k]
        t=a['total']
        assert t['total_steps']==2*4096*32*n and t['raw']==t['roots']+t['extra']
        assert t['raw']==data['total']['failed'] and t['roots']==data['total']['unique_failed_starts']
        assert t['safety']==data['total']['safety']
        if n==4000:
            assert result['time'][k]['proof']==a['receipt'] and result['time'][k]['model']==data['model']
        age=result['selected_ages'][k]
        assert len(age)==len(AGES)
        for field in age[0]:
            np.testing.assert_allclose(sum(r[field] for r in age),b['all'][field],rtol=1.e-10,atol=1.e-7)
        for i,r in enumerate(age):
            assert r['split']==(r['roots'] if i else 0) and r['both']+r['opposite']<=r['split']
            if i:
                assert r['raw']==r['opposite']+2*r['both']
                assert np.isclose(r['once']-r['twice'],r['opposite_w2']/4.,rtol=1.e-10,atol=1.e-8)
        assert b['all']['roots']<=t['acted'] and b['all']['split']<=t['selected']
        assert b['all']['actual_copy']<=t['steps']
        if k!='sprint':
            assert age[1]['roots']==0
        if k=='plain':
            assert t['selected']==b['all']['split']==0
            continue
        g=result['gate']['groups'][k]
        assert g['inputs']==a['receipt']
        z=g['total']
        assert z['chosen']==t['selected'] and z['steps']==t['steps']
        assert z['cross_steps']==t['cross_steps'] and z['cross_copies']==t['past']
        assert z['checks']==2*((n*32-1)//8)
        assert z['nominal']==z['checks']*data['limit']
        assert z['nominal']==sum(z[q] for q in ('limited_by_age_or_history','limited_by_space','vetoes','chosen'))
        assert z['unrestricted']==z['chosen']+z['vetoes']


def run(root,first,n,folder,pin):
    cfg=config(folder,pin)
    cap=cfg['limit']
    prev={}
    tags={}
    receipts={}
    for k,v in METHODS.items():
        f=Path(f'{v}S{first}U{n}.json')
        data=tags[k]=json.loads(f.read_bytes())
        assert data['stem']==f.stem
        receipts[k]=traffic.digest(f)
        audit(data,k,first,n,cap)
        if k!='plain':
            for field in ('sim','bank','ticks'):
                assert tags['plain'][field]==data[field]
        if first==74:
            for field in ('initial','start','first','initial_lr','reference'):
                assert tags['plain'][field]==data[field]
        else:
            origin=Path(f'{v}S74U4000.json')
            previous=json.loads(origin.read_bytes())
            audit(previous,k,74,4000,cap)
            parents(previous,data)
            prev[k]=traffic.digest(origin)
    d=dict(updates=n,seed=first,limit=cap,decision=pin,previous=prev,receipts=receipts,bands=AGES)
    d['traffic']=traffic.run(root,n,methods=METHODS,detail=True,first=first,sprint_age=8)
    d['gate']=gate.run(root,n,first=first,sprint_cap=cap)
    d['binary']=binary.run(root,n,methods=METHODS,first=first,sprint_age=8,save_age=True)
    d['selected_ages']={k:[binary.total(pair) for pair in zip(*(x['age_parts'] for x in v['ranks']),strict=True)]
                        for k,v in d['binary']['groups'].items()}
    if n==4000:
        d['time']={k:read_log(Path.cwd(),row['stem'],end=row['age']) for k,row in tags.items()}
    check(d,tags)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),sys.argv[5]),
                     indent=2,allow_nan=False))
