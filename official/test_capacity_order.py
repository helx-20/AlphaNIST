"""Cross-check all 51 opportunities on each path and independent status gates."""
import copy
import numpy as np
import torch
from capacity_order import NAMES,MODEL,SOURCES,CapacityOrder,PARENT,decide_source,parameters
from stream_order import FIRST,FULL,REF,ROOM,CHECK


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('invalid trial accepted')


def mock():
    row=dict(defined=True,base=1.,degenerate=[False]*11,invalid=0,differences={})
    keys=[s+'_minus_'+b for i,s in enumerate(SOURCES) for b in ('none',*SOURCES[:i])]
    for name in keys+['interaction']:
        row['differences'][name]=dict(joint=[-.5,-.1])
    scal=dict(raw=row,adam=copy.deepcopy(row))
    stats=dict(reps=10000,seed=7621124,family=11,invalid=0,scales=scal,viable=list(SOURCES[1:]),best=SOURCES[1])
    return dict(count=288,mode='formal',arms=list(SOURCES),decision=MODEL,version=PARENT,trial='hash',stats=stats,
                records=[dict(index=i,rank=j) for i in range(13100,13388) for j in (0,1)])


def gates():
    v=mock()
    assert decide_source(v)=='old8'
    reject(lambda:decide_source(dict(v,count=287)))
    s=v['stats']
    a,b=s['scales'].values()
    a['differences']['new32_minus_old32']['joint'][1]=-.2
    reject(lambda:decide_source(v))
    s['best']='new32'
    assert decide_source(v)=='new32'
    b['differences']['new32_minus_none']['joint']=[.001,.004]
    reject(lambda:decide_source(v))
    s.update(best='old8',viable=['old8','new8'])
    assert decide_source(v)=='old8'
    for key in ('new8','old8'):
        a['differences'][key+'_minus_old32']['joint'][1]=0.
    s.update(best=None,viable=[])
    assert decide_source(v)=='old32'
    reject(lambda:decide_source(dict(v,records=v['records'][::-1])))
    a['degenerate'][4]=True
    reject(lambda:decide_source(v))
    a['defined']=False
    s['viable']=None
    reject(lambda:decide_source(v))
    a.update(defined=True,degenerate=[False]*11)
    s['invalid']=1
    reject(lambda:decide_source(v))
    s.update(invalid=0,viable=[])
    assert decide_source(v)=='old32'
    a['differences']['interaction']['joint'][0]=float('nan')
    reject(lambda:decide_source(v))


def simulate(name):
    rng=np.random.default_rng(4372)
    perm=rng.permutation(FULL)
    pool=np.sort(perm[REF+ROOM:])
    j,h=parameters(name)
    assert h==(8 if name.endswith('8') else 32) and j==int(name.startswith('new'))
    m=CapacityOrder(torch.from_numpy(perm),15100,0,h,source=name)
    assert m.methods==NAMES
    chosen=[set() for _ in range(4)]
    clock=np.zeros(FULL,dtype=int)
    used=0
    ties=0
    for i,t in enumerate(CHECK):
        fresh=[0,1,7,8,15,16,31,32,63,64,65,72,120][i%13]
        born=rng.permutation(pool)
        clock[born[:fresh]]=t
        clock[born[fresh:fresh+200]]=t-rng.integers(1,8,200)
        clock[clock<t-349]=t-4
        age=t-clock
        v=rng.integers(0,8,size=(FULL,2)).astype(float)-3.
        if i%12==0:
            v*=0.
        if i%12==1:
            v[:,j]=1.e-30
        q=m.choose(t,torch.tensor(age),torch.tensor(v))
        assert q.k==min(32,fresh//2) and q.fresh==fresh
        ties+=sum(m.diag['tied'])
        for b,k in enumerate((4,8,16,32)):
            ok=[p for p in pool if h<=age[p]<=128 and (p,clock[p]) not in chosen[b] and v[p,j]>0]
            best=sorted(ok,key=lambda p:-v[p,j])[:min(k,fresh//2)]
            assert q.source[q.membership[:,b]].tolist()==sorted(best)
            chosen[b].update((p,clock[p]) for p in best)
        assert chosen[0]<=chosen[1]<=chosen[2]<=chosen[3]
        n=len(q.source) if t>=FIRST else 0
        assert q.destination.tolist()==perm[REF+used:REF+used+n].tolist()
        used+=n
    assert used==m.finish()<=480 and used>0 and ties>0


if __name__=='__main__':
    torch.set_num_threads(1)
    gates()
    for source in SOURCES:
        simulate(source)
    print('CAP_ORDER_OK')
