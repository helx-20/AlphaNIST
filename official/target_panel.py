"""Check both frozen controls against their archives and align the exact-target experiment."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import torch
from state_risk import digest
from five_development import audit,five_log,summary
from five_banks import BANKS,EVAL
from global_suite import lanes
from search_scoring import batch
from reach_source import source
from sense_actor import BUNDLE,FORK
from steer_policy import IDS,BASE
from target_policy import wrap
from target_stats import analyze,attribution,ORDER,SEED,AMPS,ORIGINAL
import steer_panel as previous

HERE=Path(__file__).resolve().parent
LOCK='17789d152cb97d31b0a5bfe011f4bf12b8e5ed1a04bc98c2f3d89a96f4486da1'
WRAP='b0d963a122556d2a946aea157563258e521ea18fed2804fd812fd3a53e6445e6'
PINS={
    "target_source.py": "d09a383a820fb4346275c25d2f08a9d89cfab0c7837d2a5d3f88bdb4d81410f1",
    "target_policy.py": "e8bc0834b2865e197c89050f8bdc95fc2ca9cade204a3426247cbfb33e206b72",
    "steer_policy.py": "0365878e6c2a5abc3c298d55b4c71cd59775a16151319f4ef472f2c340e626a6",
    "sense_actor.py": "0683dee7a9745cf5aff3914b4ca3ce894b57b78b4a3cfb7034d9dbbfeb1969d9",
    "sensitivity_model.py": "03a8d8dcfd94aeb33a9942bbb6283ff25c271269cba0bbab3d2e1d32de2bfbd8",
    "sensitivity_read.py": "08cf79c34b3fbd4d1bdb51f1fedb1773a8fd380148b4df2b9102da327029dbf6",
    "fork_head.py": "acae744d9c3152a722c2a8641990737b6ab8e52e1f82e7945855b68e50b20ba2",
    "reach_source.py": "1c7b30dbc80fb6db13a1af800200afc0f0ea478ca485b4a7bf9dd6e2a67681c7"
}
HISTORY='643165f1b09f91bd23dad810ea4ab292a608faa8bb87a914a099d7843d6fb2f3'
GOAL=ORDER[-1]


def protocol():
    previous.protocol()
    assert digest(HERE/'AIM_TARGET_CN.md')==LOCK and digest(HERE/'evaluate.py')==EVAL
    assert digest(Path('steerFive90.json'))==HISTORY
    assert sha256(wrap((HERE/'evaluate.py').read_text()).encode()).hexdigest()==WRAP
    assert all(digest(HERE/k)==v for k,v in PINS.items())
    assert AMPS=={'vplus72':2,'vgoal72':2} and GOAL=='vgoal72'


def review(t,ref,sd):
    ignored={'length','outcome','raw_over_09_10'}
    assert 'correction' not in ref and set(t)==set(ref)|{'correction'}
    assert all(t[k]==v for k,v in ref.items() if k not in ignored)
    assert t['task']==[k for k in IDS for _ in range(512)]
    c=t['correction']
    assert c['key']==GOAL and c['alpha']==2 and c['sd']==sd
    assert c['source']==BUNDLE and c['encoder']==FORK
    stopped=np.asarray(t['length']).clip(max=350)
    first=np.asarray(c['first'])
    assert first.shape==stopped.shape==(2560,) and first.dtype.kind in 'iu'
    assert (first>=0).all() and (first<=stopped).all() and ((first==0)|(first>=17)).all()
    assert c['active']==int(stopped.sum()) and 0.<c['peak']<=.0625+1.e-12
    assert 0.<c['limit']<=max(stopped)/64.+1.e-12 and c['limit']<=max(stopped)*c['peak']/4.+1.e-8
    assert np.count_nonzero(first)<=c['saturated']<=2560
    assert 0.<=c['extra']<=np.count_nonzero(first)*(350/64.-.25)+1.e-9
    assert c['saturated']*.25-1.e-8<=c['sum']-c['extra']<=2560*.25+1.e-9
    assert c['limit']<=c['sum']<=min(c['limit']*2560,c['active']/64.)+1.e-8
    return first


def controls(root):
    protocol()
    ref=json.loads(Path('steerFive90.json').read_bytes())
    previous.verify(ref)
    d,y,s=previous.collect(root,ORDER[:-1])
    for n in ORDER[:2]:
        assert d['totals'][n]==ref['totals'][n]
        for v,w in zip(d['records'],ref['records'],strict=True):
            assert v['models'][n]==w['models'][n] and v['logs'][n]==w['logs'][n]
    assert d['charges'][ORDER[1]]==ref['charges'][ORDER[1]]
    return d,y,s


def one(root,j,model,tr,row,ix,sd):
    seed,bank=list(BANKS.items())[j]
    folder=root/'fiveBanks'/str(seed)
    data,clean,slot=audit(folder,seed,{GOAL:(GOAL,model)})
    assert all(data[k]==row[k] for k in ('seed','bank','slots','initial'))
    np.testing.assert_array_equal(slot,ix)
    info=data['models'][GOAL]
    assert info['sha']==BASE and digest(folder/'bank.pt')==bank
    log=five_log('original',GOAL,seed,info,model,tr['log'],folder)
    assert log['gpu']==row['logs'][ORIGINAL]['gpu']==[0,0,1,0,1][j]
    ops=Path(f'five-{GOAL}-{seed}.log').read_text().splitlines()
    assert [s for s in ops if s.startswith('ADJUSTMENT_OPERATOR ')]==['ADJUSTMENT_OPERATOR '+WRAP]
    def trials(name):
        p=folder/(name+'.json')
        r=info if name==GOAL else row['models'][name]
        assert digest(p)==r['record']
        rows=json.loads(p.read_bytes())['trials']
        assert len(rows)==8
        return rows
    base,plus,goal=map(trials,ORDER)
    when=batch([review(t,b,sd) for t,b in zip(goal,base,strict=True)])
    q=[]
    for a,b in zip(goal,plus,strict=True):
        c=a['correction']
        q.append({k:v for k,v in c.items() if k in ('active','peak','limit','saturated','sum','extra')} |
                 {'old':b['correction']['saturated'],'shortened':sum(i>0 for i in c['first'])})
    z=lanes(folder/(GOAL+'.json'),info,clean[GOAL])[0]
    row['models'][GOAL]=info
    row['logs'][GOAL]=log
    return when,q,z


def run(root):
    d,y,slots=controls(root)
    model,tr=source(root,ORIGINAL)
    assert digest(model)==tr['sha']==BASE
    entries=[one(root,j,model,tr,row,slots[j],d['native_sd']) for j,row in enumerate(d['records'])]
    first=np.stack([it[0] for it in entries])
    budgets=sum((it[1] for it in entries),[])
    z=np.concatenate([y,np.stack([it[2] for it in entries])[...,None]],-1)
    assert z.shape==(5,5,4096,3) and first.shape==z.shape[:-1]
    totals=summary(d['records'],ORDER)
    for i,name in enumerate(ORDER):
        for a,field in enumerate(('by_task','safety','timeout')):
            assert (z[...,i]==a).sum((0,2)).tolist()==totals[name][field]
    assert len({r['record'] for rec in d['records'] for r in rec['models'].values()})==15
    assert len(budgets)==40
    old=d['charges'][ORDER[1]]
    assert sum(b['old'] for b in budgets)==old['saturated']
    q=dict(peak=max(b['peak'] for b in budgets),limit=max(b['limit'] for b in budgets),
           mean=sum(b['sum'] for b in budgets)/102400.,
           extra=sum(b['extra'] for b in budgets)/102400.,
           active=sum(b['active'] for b in budgets),saturated=sum(b['saturated'] for b in budgets),
           shortened=int((first>0).sum()),batches=40)
    assert q['shortened']==sum(b['shortened'] for b in budgets)
    d.update(order=list(ORDER),totals=totals,amplitudes=AMPS,episode_bound={'vplus72':1.,GOAL:None},
             protocol=LOCK,previous_file=HISTORY,previous_wrapper=previous.WRAP,wrapper=WRAP,
             operator=PINS,by_batch=budgets,groups=attribution(z,first),stats=analyze(z,slots))
    d['files'].update({k:digest(HERE/k) for k in ('target_stats.py','target_panel.py')})
    d['charges'][GOAL]=q
    for k in ('gained','lost','net'):
        assert sum(g[k] for g in d['groups'])==d['stats']['items']['goal_two'][k]
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
