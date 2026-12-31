"""Read matched 84k-86k training logs, Adam states and pre-clamp actor drift on offline inputs."""
from pathlib import Path
from collections import Counter
import itertools,hashlib,re,sys,json,math
import torch
import numpy as np
import actor_audit as actor

PAIRS={'P':'SearchGrowplainS80U4000','W':'WpickGrowplainS80U2000','R':'MixedGrowplainS80U2000'}
STD='distribution.std_param'
INIT='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
OBS='6b3987c144d5f52cfc26a7a25e72d553a7408d441b7c8fe8c8b35ce77aa6a931'
LOW=float(np.float32(1.e-5))
AGES=tuple(range(84200,86001,200))


def load_inputs(root):
    p=root/'balanced20/forkMain/panel.pt'
    assert actor.digest(p)==OBS
    d=actor.load(p)
    s=d['states']
    actor.validate(d['rows'],s)
    obs=actor.TensorDict({k:s['obs_'+k]for k in ('policy','perception')},batch_size=[5900])
    assert obs['policy'].shape==(5900,150) and obs['perception'].shape==(5900,2304)
    assert s['control'].dtype==torch.bool and s['control'].sum()==2414
    return obs,s['control']


def logs(raw,tag,ages=AGES):
    prefix={}
    assert tuple(ages)==tuple(sorted(set(ages))) and ages[-1]<=86000
    u=32 if tag=='P' else 128
    for age in ages:
        m,=re.finditer(rb'(?m)^VERIFIED (\S+/model_'+str(age).encode()+rb'\.pt) '+
                       str((age-84000)*u).encode()+rb' (\d+)\n',raw)
        assert int(m[2])>=(age-84000)*u
        prefix[age]=(Path(m[1].decode()),hashlib.sha256(raw[:m.end()]).hexdigest())
    rows={80:[],81:[]}
    parent=set()
    n=ages[-1]-84000
    for b in raw[:m.end()].decode(errors='replace').splitlines():
        if b.startswith('POOL_PARENT '):
            _,s,h,age,step,obs,lr=b.split()
            assert (h,age,step,obs)==(INIT,'84000','1680020','16515203072')
            assert float(lr)==5.0625003495952114e-05 and int(s)not in parent
            parent.add(int(s))
        if not b.startswith('POOL_UPDATE '):continue
        _,s,k,e,r=b.split()
        if int(k)>n:continue
        assert int(k)==len(rows[int(s)])+1 and float(e)==.006
        assert LOW<=float(r)<=.01 and float(np.float32(float(r)))==float(r)
        rows[int(s)].append(float(r))
    assert parent=={80,81} and len(rows[80])==n and rows[80]==rows[81]
    return prefix,rows[80]


def consecutive(rates):
    assert rates
    low=[r==LOW for r in rates]
    hits=[j+1 for j,q in enumerate(low)if q]
    peak=max((sum(1 for _ in g)for k,g in itertools.groupby(low)if k),default=0)
    tail=next((i for i,k in enumerate(reversed(low)) if not k),len(low))
    return dict(first=hits[0]if hits else None,count=len(hits),longest=peak,tail=tail,
                high=max(rates),end=rates[-1],mean=math.fsum(rates)/len(rates))


def checkpoint(src,age,net,obs):
    d=actor.load(src)
    assert d['iter']==age
    mu,std=actor.inference(net,obs,d['actor_state_dict'])
    opt=d['optimizer_state_dict']
    group,=opt['param_groups']
    ids=group['params']
    assert ids==list(range(len(ids))) and set(ids)==set(opt['state'])
    params=list(net.named_parameters())
    assert params[4][0]==STD and sum(n==STD for n,_ in params)==1
    assert len(params)==23
    for j,s in opt['state'].items():
        assert float(s['step'])==age*20+20
        for a in ['exp_avg','exp_avg_sq']:
            assert torch.isfinite(s[a]).all()
            if j<len(params):assert params[j][1].shape==s[a].shape
    s=opt['state'][4]
    moment=s['exp_avg_sq'].double().sqrt()
    assert s['exp_avg'].shape==moment.shape==std.shape==(8,)
    return dict(age=age,model=actor.digest(src),lr=group['lr'],steps=int(s['step']),
                betas=group['betas'],std=std.tolist(),m=s['exp_avg'].tolist(),rms=moment.tolist()),(mu,std)


def interval(left,right,which):
    a,s=left
    b,t=right
    d=(a[which]-b[which]).square().mean(0)
    scale=.5*((s/t).square()-1-2*torch.log(s/t))
    pos=.5*d/t.square()
    assert (scale>=-1.e-12).all() and torch.isfinite(pos+scale).all()
    return dict(rows=int(which.sum()),rms_move=d.sqrt().tolist(),mean_part=pos.tolist(),scale_part=scale.tolist())


def chain(root,jobs,base):
    obs,ctl=load_inputs(root)
    groups=dict(all=torch.ones_like(ctl,dtype=torch.bool),controls=ctl,other=~ctl)
    net=actor.network(obs)
    p,=(jobs/'SearchGrowplainS78U4000/logs/rsl_rl/nist').glob('*/model_84000.pt')
    original,state=checkpoint(p,84000,net,obs)
    assert original['model']==INIT
    result={}
    for tag,stem in PAIRS.items():
        item,rates=logs((base/(stem+'.log')).read_bytes(),tag)
        prev=state
        summary=[]
        for j,(age,(path,h)) in enumerate(item.items()):
            assert path.is_file() and path.resolve().is_relative_to((jobs/stem).resolve())
            doc,now=checkpoint(path,age,net,obs)
            z=rates[200*j:200*(j+1)]
            assert doc['lr']==z[-1]
            doc.update(prefix=h,rates=consecutive(z),move={k:interval(prev,now,mask) for k,mask in groups.items()})
            summary.append(doc)
            prev=now
        result[tag]=dict(points=summary,report=consecutive(rates),curve=rates)
        print(tag,result[tag]['report'])
        for v in summary:
            u=v['move']['all']
            a=np.add(u['mean_part'],u['scale_part'])
            print(v['age'],v['rates']['count'],*[round(t,5)for t in
                 (v['std'][3],v['rms'][3],u['rms_move'][3],a[3]/a.sum(),a.sum())])
    return dict(start=original,series=result,proof=dict(panel=OBS,actor=actor.digest(Path(actor.__file__)),
                pipeline=actor.digest(Path(__file__)),ppo=actor.digest(Path(actor.__file__).with_name('weighted_ppo.py'))))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(118884)
    v=chain(*map(Path,sys.argv[1:4]))
    with Path(sys.argv[4]).open('x') as f:
        json.dump(v,f,sort_keys=True,allow_nan=False,separators=(',',':'))
        f.write('\n')
