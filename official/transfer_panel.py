"""Verify matched starts and the common adjustment across 72k and 84k trials."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import torch
from state_risk import digest,load
from five_development import audit,five_log,summary
from five_banks import BANKS,EVAL
from fixed_five import TASKS,STAMP,SEEDS
from replica_metric import check_slots
from global_suite import lanes
from steady_source import source
from sense_actor import FORK,BUNDLE
from transfer_source import ORIGINAL
from transfer_policy import AMPS,BASE,wrap
from steer_policy import IDS
from transfer_stats import analyze,ORDER as BOTH
import steer_panel as previous

ORDER=BOTH[2:]
HERE=Path(__file__).resolve().parent
LOCK='ab3fbea96ddd1d8e1edab506b38a4ecb6f31eae52cda84441671800842476ef8'
WRAP='0efd05d8f4ddbe95d964504291875c0c3cfb18ffe886d1bc94dc93f362dbadb0'
PINS={
    "transfer_source.py": "876cf7792ae27eaf35553c89b7c1b1a56031b242d02c3bd185351c9e9e690dd2",
    "transfer_policy.py": "83192e057b98846c3886c8b664e6370ddec9f7969b2983b31f36fdfb1fee7214",
    "steer_policy.py": "0365878e6c2a5abc3c298d55b4c71cd59775a16151319f4ef472f2c340e626a6",
    "sense_actor.py": "0683dee7a9745cf5aff3914b4ca3ce894b57b78b4a3cfb7034d9dbbfeb1969d9",
    "sensitivity_model.py": "03a8d8dcfd94aeb33a9942bbb6283ff25c271269cba0bbab3d2e1d32de2bfbd8",
    "sensitivity_read.py": "08cf79c34b3fbd4d1bdb51f1fedb1773a8fd380148b4df2b9102da327029dbf6",
    "fork_head.py": "acae744d9c3152a722c2a8641990737b6ab8e52e1f82e7945855b68e50b20ba2",
    "steady_source.py": "aab5333fa91a8e8851ca7db4c085613cad35c3f7e61af53f5bea207af62cefb0",
    "steer_panel.py": "49775bc1ed22830220ad862604f8ba5fd7fdd8a203cc111fc6f47320c0d1f94f",
    "steer_stats.py": "458e73f774410a4eed70c57a041061ee8e0a9b55f635af5d2eb60ad72bfd2494",
    "probe_stats.py": "5adf652b5e6c6d6ba57469863cedd08573f96b4efb5d5272d7f73eb358c0244a"
}


def compare_starts(a,b):
    ignore={'model','sha','length','outcome','raw_over_09_10'}
    assert len(a)==len(b)==8
    for t,u in zip(a,b,strict=True):
        assert t['sha']==previous.BASE and u['sha']==BASE and t['model']!=u['model']
        assert not any('correction' in r for r in (t,u))
        assert set(t)==set(u) and ignore<=set(t)
        assert all(t[k]==u[k] for k in t if k not in ignore)


def protocol():
    assert digest(HERE/'evaluate.py')==EVAL and digest(HERE/'TRANSFER_CN.md')==LOCK
    assert sha256(wrap((HERE/'evaluate.py').read_text()).encode()).hexdigest()==WRAP
    assert all(digest(HERE/k)==v for k,v in PINS.items())
    assert digest(Path('Sensitivity88v1Sealed.pt'))==BUNDLE
    assert digest(Path('anchor85pilot/forkhead76.pt'))==FORK
    assert AMPS=={ORDER[1]:previous.AMPS[BOTH[1]]}=={'vplus84':2}


def review(t,ref,name,sd):
    ignored={'length','outcome','raw_over_09_10'}
    assert 'correction' not in ref and set(t)==set(ref)|({'correction'} if name!=ORIGINAL else set())
    assert all(t[k]==v for k,v in ref.items() if k not in ignored)
    assert t['task']==[k for k in IDS for _ in range(512)]
    if name==ORIGINAL:
        return None
    c=t['correction']
    assert c['key']==name and c['alpha']==AMPS[name]
    assert c['source']==BUNDLE and c['encoder']==FORK and c['sd']==sd
    assert c['active']==sum(min(ti,350) for ti in t['length'])
    assert 0<=c['saturated']<=2560 and 0.<c['limit']<=.25+1.e-12
    assert c['saturated']*.25-1.e-8<=c['sum']<=c['limit']*2560+1.e-9
    assert 0.<c['peak']<=AMPS[name]**2/64.+1.e-12
    return {k:c[k] for k in ('active','saturated','sum','limit','peak')}


def collect(root,names=ORDER):
    protocol()
    assert names[0]==ORIGINAL and set(names)<=set(ORDER) and len(names)==len(set(names))>=2
    model,tr=source(root,ORIGINAL)
    assert tr['sha']==BASE==digest(model) and tr['entropy_off']==0
    sd=load(model)['actor_state_dict']['distribution.std_param'].tolist()
    assert len(sd)==8 and min(sd)>0.
    records=[]
    frames=[];slots=[]
    budgets={name:[] for name in names[1:]}
    for j,(seed,bank) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==bank
        current=None
        state=[]
        base=json.loads((folder/(ORIGINAL+'.json')).read_bytes())['trials']
        for name in names:
            # The actor is intentionally shared. Audit each file, then compare physical starts.
            entry,raw,ix=audit(folder,seed,{name:(name,model)})
            if current is None:
                current=entry
                current['logs']={}
                slots.append(ix)
            assert all(entry[k]==current[k] for k in ('initial','seed','bank','slots'))
            np.testing.assert_array_equal(ix,slots[-1])
            row=entry['models'][name]
            assert row['sha']==BASE
            current['models'][name]=row
            log=current['logs'][name]=five_log('original',name,seed,row,model,tr['log'],folder)
            assert log['gpu']==[0,0,1,0,1][j]
            lines=Path(f'five-{name}-{seed}.log').read_text().splitlines()
            op=[v for v in lines if v.startswith('ADJUSTMENT_OPERATOR ')]
            assert op==([] if name==ORIGINAL else ['ADJUSTMENT_OPERATOR '+WRAP])
            file=folder/(name+'.json')
            for t,ref in zip(json.loads(file.read_bytes())['trials'],base,strict=True):
                q=review(t,ref,name,sd)
                if q is not None:
                    budgets[name].append(q)
            state.append(lanes(file,row,raw[name])[0])
        records.append(current)
        frames.append(np.stack(state,-1))
    ss=np.stack(slots)
    check_slots(ss)
    z=np.stack(frames)
    totals=summary(records,names)
    for i,name in enumerate(names):
        for a,field in enumerate(('by_task','safety','timeout')):
            assert (z[...,i]==a).sum((0,2)).tolist()==totals[name][field]
    doc=dict(machine='original',age=84000,actor=BASE,order=list(names),tasks=list(TASKS),trials=102400,
             slots=37530,manifest=STAMP,records=records,totals=totals,native_sd=sd,amplitudes=AMPS,
             protocol=LOCK,wrapper=WRAP,operator=PINS,files={k:digest(HERE/k) for k in
             ('transfer_stats.py','transfer_panel.py')},head=BUNDLE,risk=FORK,charges={})
    for k,v in budgets.items():
        assert len(v)==40
        doc['charges'][k]=dict(peak=max(r['peak'] for r in v),limit=max(r['limit'] for r in v),
            mean=sum(r['sum'] for r in v)/102400.,active=sum(r['active'] for r in v),
            saturated=sum(r['saturated'] for r in v),batches=len(v))
    assert tuple(names)==ORDER and tuple(r['seed'] for r in records)==SEEDS
    return doc,z,ss



def verify(result):
    early,late=result['early'],result['late']
    previous.verify(early)
    assert early['age']==72000 and late['age']==84000
    assert tuple(early['order']+late['order'])==BOTH and late['actor']==BASE
    assert late['operator']==PINS and late['wrapper']==WRAP and late['protocol']==LOCK
    assert late['amplitudes']==AMPS and set(late['charges'])==set(ORDER[1:])
    assert early['head']==late['head']==BUNDLE and early['risk']==late['risk']==FORK
    for k in ('tasks','slots','trials','machine','manifest'):
        assert early[k]==late[k]
    for x,y in zip(early['records'],late['records'],strict=True):
        for k in ('seed','bank','initial','slots'):
            assert x[k]==y[k]
        assert set(y['models'])==set(ORDER)
        assert all(m['sha']==BASE for m in y['models'].values())
    assert summary(late['records'],ORDER)==late['totals']
    stats=result['stats']
    assert tuple(stats['order'])==BOTH
    totals=[(early if i<2 else late)['totals'][key] for i,key in enumerate(BOTH)]
    for i,v in enumerate(totals):
        assert v['success']==sum(v['by_task']) and abs(v['success']/102400-v['macro'])<1.e-12
        for j in range(5):
            assert sum(v[k][j] for k in ('by_task','safety','timeout'))==20480
        m=stats['transitions'][i//2]
        assert m['age']==[72000,84000][i//2]
        matrix=np.array(m['base_to_adjusted'])
        assert matrix.shape==(5,3,3) and (matrix>=0).all()
        np.testing.assert_array_equal(matrix.sum(2-i%2),np.array([v[k] for k in ('by_task','safety','timeout')]).T)
        assert m['gained']==matrix[:,1:,0].sum() and m['lost']==matrix[:,0,1:].sum()
        assert m['net']==m['gained']-m['lost']
    return totals


def run(root):
    early,a,i=previous.collect(root,BOTH[:2])
    late,b,j=collect(root)
    np.testing.assert_array_equal(i,j)
    for seed in BANKS:
        folder=root/'fiveBanks'/str(seed)
        compare_starts(*(json.loads((folder/(k+'.json')).read_bytes())['trials'] for k in BOTH[::2]))
    d=dict(early=early,late=late,stats=analyze(np.concatenate((a,b),-1),i))
    verify(d)
    return d


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
