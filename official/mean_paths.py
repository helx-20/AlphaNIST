"""Raw five-bank pairing for empirically observed timeout recurrences. No adaptive policy selection."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from mean_note import N,STAGES,COMP,validate,unpack
from replica_metric import check_slots
from slowdown import outcomes
from search_scoring import batch
from case_card import value


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(root,d,k):
    mats=[]
    keys=[]
    devices=[]
    for rec in d['records']:
        path=root/'fiveBanks'/str(rec['seed'])/(k+'.json')
        info=rec['models'][k]
        assert digest(path)==info['record']
        z=json.loads(path.read_bytes())
        assert z['horizon_steps']==375 and len(z['trials'])==8
        for i,r in enumerate(z['trials']):
            assert r['seed']==rec['seed']+i and r['factor']==.9
            assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
            assert r['initial']==rec['initial'][i] and r['sha']==info['sha']==d['totals'][k]['sha']
            assert r['lane']==list(range(2560))
            assert r['task']==[r['names'].index(t) for t in d['tasks'] for j in range(512)]
        y=batch(outcomes(*[np.array([r[t] for r in z['trials']]) for t in ('outcome','length')])[0])
        q=batch(np.array([r['slots'] for r in z['trials']],dtype=np.int64))
        for i,term in enumerate(('by_task','safety','timeout')):
            assert (y==i).sum(1).tolist()==info[term]
        assert [len(set(x)) for x in q]==rec['slots']
        mats.append(y)
        keys.append(q)
        devices.append(rec['logs'][k]['gpu'])
    slots=np.stack(keys)
    check_slots(slots)
    return np.stack(mats),slots,np.array(devices)


def groups(key,y,lane):
    # key includes the bank; task is a property of a slot within its bank.
    sid,rev,n=np.unique(key,return_inverse=True,return_counts=True)
    n=n[rev]
    wins=np.bincount(rev,weights=(y==0).astype(int)).astype(int)[rev]
    time=np.bincount(rev,weights=(y==2).astype(int)).astype(int)[rev]
    assert ((wins+time<=n)&(n>=1)).all()
    assert lane.shape==y.shape and lane.min()>=0 and lane.max()<2560
    _,loc=np.unique((key.astype(np.int64)*2560+lane),return_inverse=True)
    same=np.bincount(loc,weights=(y==0).astype(int)).astype(int)[loc]
    assert (same<=wins).all()
    mask=y==2
    support=(n>1)&mask
    q=mask&(wins>0)
    all_t=support&(time==n)
    rem=support&~q&~all_t
    assert (support==(q|all_t|rem)).all()
    return dict(total=int(mask.sum()),single=int((mask&(n==1)).sum()),repeated=int(support.sum()),
                same_slot_success=int(q.sum()),other_lane_success=int((q&(wins>same)).sum()),
                same_lane_success=int((q&(same>0)).sum()),repeat_timeout_only=int(all_t.sum()),
                mixed_safety=int(rem.sum()),slots=len(np.unique(key[mask])),
                repeat_slots=len(np.unique(key[support])),slots_with_success=len(np.unique(key[q])),
                always_timeout_slots=len(np.unique(key[all_t])),
                slot_success_equivalent=float((wins[support]/(n[support]-1)).sum()))


def one(k,x,y,lane,w=None,gate=None):
    assert k.shape==x.shape==y.shape and x.ndim==1 and np.isin(x,[0,1,2]).all() and np.isin(y,[0,1,2]).all()
    t=np.bincount(x*3+y,minlength=9).reshape(3,3)
    panel=dict(n=len(k),matrix=t,mean=groups(k,y,lane),native=groups(k,x,lane))
    if w is not None:
        assert w.shape==x.shape==gate.shape and gate.dtype==bool and np.isin(w,[0,1,2]).all()
        def cube(mask):
            r=np.bincount((9*x+3*y+w)[mask],minlength=27).reshape(3,3,3)
            assert r.sum()==mask.sum()
            assert np.array_equal(r.sum(2),np.bincount((3*x+y)[mask],minlength=9).reshape(3,3))
            return r
        panel['all']=cube(np.ones_like(gate))
        panel['matched']=cube(gate)
        panel['other']=cube(~gate)
        assert np.array_equal(panel['all'],panel['matched']+panel['other'])
    return panel


def source(root,folder,t):
    files={}
    def get(name):
        p=folder/(name+'.json')
        files[p.name]=digest(p)
        return json.loads(p.read_bytes())
    d=get('meanPoint122'+t)
    assert d['stage']==t
    base=validate(d)
    unpack(d)
    a,b=d['order']
    x,key,raw=collect(root,d,a)
    y,q,mean=collect(root,d,b)
    assert np.array_equal(raw,mean) and np.array_equal(key,q)
    scale=third=matched=None
    if t in COMP:
        f,k,scale=COMP[t]
        data=get(f)
        assert validate(data)==base and d['manifest']==data['manifest']
        if t=='A92':assert data['rates']==[.4,.5,.6,1.] and k=='j797five92'
        else:assert data['scale']==scale
        w,kw,third=collect(root,data,k)
        assert np.array_equal(key,kw)
        assert third.tolist()==([1]*5 if t.startswith('A') else raw.tolist())
        matched=np.broadcast_to((third==raw)[:,None,None],x.shape)
    slot=key+8192*np.arange(5)[:,None,None]
    assert len(np.unique(slot))==37530 and len(np.unique(slot))==sum(len(np.unique(t)) for t in slot.transpose(1,0,2))
    lanes=np.broadcast_to(batch(np.tile(np.arange(2560),(8,1))),x.shape)
    panel={}
    for j,g in enumerate(['all',*d['tasks']]):
        mask=np.ones_like(slot,dtype=bool)
        if j:mask[:,np.arange(5)!=j-1]=False
        rec=one(slot[mask],x[mask],y[mask],lanes[mask],*(() if matched is None else (w[mask],matched[mask])))
        assert rec['matrix'].tolist()==(d['native_to_mean'] if not j else d['tasks_native_to_mean'][j-1])
        panel[g]=rec
    for col in ('native','mean'):
        for m in panel['all'][col]:
            np.testing.assert_allclose(sum(panel[g][col][m] for g in d['tasks']),panel['all'][col][m])
    if matched is not None:
        assert np.array_equal(panel['all']['all'],sum(panel[g]['all'] for g in d['tasks']))
    return value(dict(stage=t,files=files,tasks=d['tasks'],panels=panel,noise=scale,cards=raw,scaled=third))


if __name__=='__main__':
    assert sys.argv[3] in STAGES and Path(sys.argv[2]).resolve()==Path(__file__).resolve().parent
    result=source(Path(sys.argv[1]),Path(__file__).parent,sys.argv[3])
    print(json.dumps(result,indent=2,allow_nan=False))
