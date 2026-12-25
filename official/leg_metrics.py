"""Audit the paired 76k restarts, capacity, occupied steps and failure ledger."""
import sys,json
from pathlib import Path
import torch
import renew_traffic as traffic
import renew_gate as gate
import renew_binary as binary
from renew_time import read_log

GROUPS={'plain':'SearchGrowplain','price':'RenewPrice'}


def check(old,data,key,n):
    assert old['age']==76000 and data['age']==76000+n
    assert data['parent']==data['start']==old['model']['sha']
    assert data['initial_lr']==old['lr']
    assert data['reference']['model']==old['changes'][-1]['network']
    assert data['reference']['q']==old['refresh'][-1]['q']
    assert old['bank']==data['bank'] and old['sim']==data['sim']
    assert data['entropy_on']==data['updates']==n and not data['solver_faults'] and data['entropy_off']==0
    assert [z['seed'] for z in data['ranks']]==[76,77]
    if key=='price':
        for k in ('fit','center','limit','rule'):
            assert data[k]==old[k]
        assert data['rule']=='price' and data['limit']==20
        assert data['arm']=='tree'
    else:
        assert key=='plain' and data['arm']=='control'


def check_results(d,n):
    a=d['traffic']['groups']
    b=d['binary']['groups']
    g=d['gate']['groups']['price']
    assert g['inputs']==a['price']['receipt']
    for k in GROUPS:
        t=a[k]['total']
        assert t['total_steps']==n*32*4096*2
        assert t['raw']==t['roots']+t['extra']
        assert b[k]['proof']==a[k]['receipt']
        if n==4000:
            assert d['time'][k]['proof']==a[k]['receipt']
    t=a['price']['total']
    z=g['total']
    assert t['selected']==z['chosen'] and t['steps']==z['steps']
    assert t['cross_steps']==z['cross_steps']
    assert t['past']==z['cross_copies'] and t['censored']==z['censored']
    assert z['checks']==2*((n*32-1)//8)
    assert z['chosen']+z['vetoes']==z['unrestricted']


def run(root,n):
    assert n in (36,4000)
    previous={}
    anchors={}
    for k,v in GROUPS.items():
        f=Path(v+'S74U4000.json')
        old=json.loads(f.read_bytes())
        stem=v+f'S76U{n}'
        data=json.loads(Path(stem+'.json').read_bytes())
        assert old['stem']==f.stem and data['stem']==stem
        check(old,data,k,n)
        previous[k]=dict(proof=traffic.digest(f),parent=old['parent'],start=data['start'],
                         model=data['reference']['model'],table=data['reference']['table'])
        anchors[k]=(data['initial'],data['start'],data['first'])
    assert previous['plain']['parent']==previous['price']['parent']
    traffic.check_origins(anchors,76)
    d=dict(updates=n,starts=previous)
    d['traffic']=traffic.run(root,n,methods=GROUPS,detail=True,first=76)
    d['gate']=gate.run(root,n,first=76)
    d['binary']=binary.run(root,n,methods=GROUPS,first=76)
    if n==4000:
        d['time']={k:read_log(Path.cwd(),v+'S76U4000',end=80000) for k,v in GROUPS.items()}
    check_results(d,n)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
