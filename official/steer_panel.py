"""Check every trial and policy input before the five registered paired comparisons."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import torch
from state_risk import digest,load
from five_development import audit,five_log,summary
from five_banks import BANKS,EVAL
import re
from fixed_five import TASKS,STAMP,SEEDS
from replica_metric import check_slots
from global_suite import lanes
from reach_source import source
from sense_actor import FORK,BUNDLE
from steer_source import ORIGINAL
from steer_policy import AMPS,BASE,IDS,wrap
from steer_stats import analyze,ORDER

HERE=Path(__file__).resolve().parent
LOCK='b444f228f96280b8e995fe7a9582c4d180b0897529fbc72206a1fabe9fab0d5e'
WRAP='ee4f798f77811e57c898d830b8c5681aa2473b92297a0cfe84ffcd56df4f5e1c'
PINS={
    "steer_source.py": "764e7e37349b6d763446c4e598e221ba005091dabbc69767904651e58d5a10ab",
    "steer_policy.py": "0365878e6c2a5abc3c298d55b4c71cd59775a16151319f4ef472f2c340e626a6",
    "sense_actor.py": "0683dee7a9745cf5aff3914b4ca3ce894b57b78b4a3cfb7034d9dbbfeb1969d9",
    "sensitivity_model.py": "03a8d8dcfd94aeb33a9942bbb6283ff25c271269cba0bbab3d2e1d32de2bfbd8",
    "sensitivity_read.py": "08cf79c34b3fbd4d1bdb51f1fedb1773a8fd380148b4df2b9102da327029dbf6",
    "fork_head.py": "acae744d9c3152a722c2a8641990737b6ab8e52e1f82e7945855b68e50b20ba2",
    "reach_source.py": "1c7b30dbc80fb6db13a1af800200afc0f0ea478ca485b4a7bf9dd6e2a67681c7"
}


def verify(result):
    """Check the actual five trial manifests, not only the claimed identifier."""
    assert result['manifest']==STAMP and result['slots']==37530 and result['trials']==102400
    if 'tasks' in result:
        assert tuple(result['tasks'])==TASKS
    rows=[{k:r[k] for k in ('seed','bank','initial','slots')} for r in result['records']]
    assert tuple(r['seed'] for r in rows)==SEEDS
    assert sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()==STAMP
    assert sum(sum(r['slots']) for r in rows)==37530 and all(len(r['initial'])==8 for r in rows)
    names=result['order']
    assert len(names)==len(set(names))>=2 and set(names)==set(result['totals'])
    for r in result['records']:
        assert set(r['models'])==set(names)
    def valid(v):
        return isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) is not None
    seen=set()
    # All four settings intentionally share one checkpoint. Identify variants by their multiplier.
    assert names[0]==ORIGINAL and result['actor']==BASE and result['amplitudes']==AMPS
    assert set(names)<=set(ORDER) and len({AMPS.get(k,0) for k in names})==len(names)
    assert {v['sha'] for v in result['totals'].values()}=={BASE}
    assert set(result['charges'])==set(names[1:]) and result['wrapper']==WRAP
    for name in names:
        v=result['totals'][name]
        assert valid(v['sha'])
        parts=[r['models'][name] for r in result['records']]
        assert {p['sha'] for p in parts}=={v['sha']}
        for p in parts:
            sign=p.get('record')
            assert valid(sign) and sign not in seen
            seen.add(sign)
        for item,n in [(v,20480)]+[(p,4096) for p in parts]:
            assert all(len(item[k])==5 for k in ('by_task','safety','timeout'))
            assert sum(item['by_task'])==item['success']
            assert abs(item['macro']-item['success']/(5*n))<1.e-12
            for a,b,c in zip(item['by_task'],item['safety'],item['timeout']):
                assert all(type(i) is int and 0<=i<=n for i in (a,b,c)) and a+b+c==n
        for k in ('by_task','safety','timeout'):
            assert [sum(u) for u in zip(*(p[k] for p in parts))]==v[k]
    return rows


def protocol():
    assert digest(HERE/'evaluate.py')==EVAL and digest(HERE/'STEER_CN.md')==LOCK
    assert sha256(wrap((HERE/'evaluate.py').read_text()).encode()).hexdigest()==WRAP
    assert all(digest(HERE/k)==v for k,v in PINS.items())
    assert digest(Path('Sensitivity88v1Sealed.pt'))==BUNDLE
    assert digest(Path('anchor85pilot/forkhead76.pt'))==FORK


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
    doc=dict(machine='original',age=72000,actor=BASE,order=list(names),tasks=list(TASKS),trials=102400,
             slots=37530,manifest=STAMP,records=records,totals=totals,native_sd=sd,amplitudes=AMPS,
             protocol=LOCK,wrapper=WRAP,operator=PINS,files={k:digest(HERE/k) for k in
             ('steer_stats.py','steer_panel.py')},head=BUNDLE,risk=FORK,charges={})
    for k,v in budgets.items():
        assert len(v)==40
        doc['charges'][k]=dict(peak=max(r['peak'] for r in v),limit=max(r['limit'] for r in v),
            mean=sum(r['sum'] for r in v)/102400.,active=sum(r['active'] for r in v),
            saturated=sum(r['saturated'] for r in v),batches=len(v))
    verify(doc)
    return doc,z,ss


def run(root):
    d,z,s=collect(root)
    d['stats']=analyze(z,s)
    return d


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
