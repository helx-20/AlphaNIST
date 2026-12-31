"""Only read sealed checkpoints, learning-rate logs and the common offline training probe."""
from pathlib import Path
import hashlib,math,sys,json,re
import torch
import pick_rate_read as read
from pick_rate_read import actor,checkpoint,load_inputs,consecutive
from guard import limits
import guard


def law(code):
    assert code in ('W','R','P','A','W2','R2')
    return dict(family=dict(W='Wpick',R='Mixed',A='Stepwise',P='Search')[code[0]],
                first=(90 if code.endswith('2') else 80),end=(86 if code.endswith('2') else 92),
                steps=128 if code[0] in 'WR' else 32,length=2 if code[0] in 'WR' else 4)


def expected(mu,sigma,bound):
    assert mu.dtype==sigma.dtype==torch.float64 and mu.shape[-1]==8 and sigma.shape==(8,)
    assert torch.all(sigma>0) and torch.all(bound>0) and bound.shape==(7,)
    t=mu[...,:7]
    sd=sigma[:7]
    lo=(-bound-t)/sd
    hi=(bound-t)/sd
    cdf=lambda x:.5*torch.erfc(-x/math.sqrt(2))
    density=lambda x:torch.exp(-x.square()*.5)/math.sqrt(2*math.pi)
    p,q=cdf(lo),cdf(-hi)
    x=(q-p)*bound+t*(1-p-q)+sd*(density(lo)-density(hi))
    assert torch.isfinite(x).all() and (x.abs()<=bound+1.e-10).all()
    return torch.cat((x,mu[...,7:]),-1)


def shifts(before,after,which,bound):
    a,b=before
    c,d=after
    m,n=a[which],c[which]
    # Simultaneous swap of all standard deviations. Shapley on the mean vector, not its norm.
    old,new=expected(m,b,bound),expected(n,d,bound)
    u,v=expected(n,b,bound),expected(m,d,bound)
    actor_part=.5*((u-old)+(new-v))
    scale_part=.5*((v-old)+(new-u))
    torch.testing.assert_close(actor_part+scale_part,new-old,rtol=1e-12,atol=1e-12)
    assert torch.all(actor_part.abs()<=(n-m).abs()+1.e-11)
    return {k:x.square().mean(0).sqrt().tolist() for k,x in
            dict(policy=n-m,network=actor_part,scales=scale_part,total=new-old).items()}


def stream(raw,first,base,length,ticks,holder):
    assert type(first) is int and length in (2000,4000) and ticks==(128 if length==2000 else 32)
    sequence={}
    for age in range(base+200,base+length+1,200):
        verified,=re.finditer(rb'(?m)^VERIFIED (\S+/model_'+str(age).encode()+rb'\.pt) '+
                              str((age-base)*ticks).encode()+rb' (\d+)\n',raw)
        assert int(verified[2])>=(age-base)*ticks
        sequence[age]=Path(verified[1].decode()),hashlib.sha256(raw[:verified.end()]).hexdigest()
    seeds={first:[],first+1:[]}
    parents=set()
    for line in raw.decode(errors='replace').splitlines():
        if line.startswith('POOL_PARENT '):
            _,s,h,a,t,n,lr=line.split()
            assert (h,int(a),int(t),int(n),float(lr))==(holder['model'],base,20*(base+1),
                    16515203072+(base-84000)*262144,holder['lr'])
            assert int(s) in seeds and int(s) not in parents
            parents.add(int(s))
        if line.startswith('POOL_UPDATE '):
            _,s,k,e,l=line.split()
            assert int(s) in parents
            row=seeds[int(s)]
            assert int(k)==len(row)+1 and float(e)==.006
            assert read.LOW<=float(l)<=.01
            row.append(float(l))
    assert parents==set(seeds) and len(seeds[first])==length and seeds[first]==seeds[first+1]
    return sequence,seeds[first]


def segment(jobs,folder,net,obs,groups,bound,first,base,config,holder,state):
    length=config['length']*1000
    stem=config['family']+f'GrowplainS{first}U{length}'
    raw=(folder/(stem+'.log')).read_bytes()
    file=folder/(stem+'.json')
    d=json.loads(file.read_bytes())
    assert d['log']==hashlib.sha256(raw).hexdigest() and d['stem']==stem and d['updates']==length
    assert not d['solver_faults'] and d['start']==d['parent']==holder['model'] and d['initial_lr']==holder['lr']
    assert (d['entropy_on'],d['entropy_off'])==(length,0)
    times,rates=stream(raw,first,base,length,config['steps'],holder)
    block_start=state
    result=[]
    for j,(age,(path,h)) in enumerate(times.items()):
        assert path.resolve().is_relative_to((jobs/stem).resolve())
        it,current=checkpoint(path,age,net,obs)
        z=rates[j*200:j*200+200]
        assert len(z)==200 and z[-1]==it['lr']
        it.update(prefix=h,rates=consecutive(z),move={k:shifts(state,current,ix,bound) for k,ix in groups.items()})
        result.append(it)
        state=current
    assert it['prefix']==d['prefix'] and it['model']==d['model']['sha'] and it['lr']==d['lr']
    return dict(stem=stem,source=actor.digest(file),log=d['log'],base=base,first=first,parent=holder['model'],
                points=result,report=consecutive(rates),curve=rates,
                net={k:shifts(block_start,state,ix,bound) for k,ix in groups.items()}),it,state


def run(root,jobs,folder,code,end):
    assert actor.digest(Path(actor.__file__))=='3733916b628f9d2e5872fb86e242c87d9eb49de8bbea8febdf502a325e11ebc8'
    assert actor.digest(Path(guard.__file__))=='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
    assert actor.digest(Path(read.__file__))=='c5e0d796a794ff72393b273de524155f5ee6a26001b9b0616552bc460c6201ce'
    c=law(code)
    assert 84<end<=c['end'] and (end-84)%c['length']==0
    obs,ctl=load_inputs(root)
    groups=dict(all=torch.ones_like(ctl,dtype=torch.bool),controls=ctl,other=~ctl)
    net=actor.network(obs)
    bound=limits('cpu',.9).double()
    p,=(jobs/'SearchGrowplainS78U4000/logs/rsl_rl/nist').glob('*/model_84000.pt')
    start,previous=checkpoint(p,84000,net,obs)
    assert start['model']==read.INIT
    last=start
    series=[]
    for j,i in enumerate(range(84,end,c['length'])):
        data,last,previous=segment(jobs,folder,net,obs,groups,bound,c['first']+2*j,1000*i,c,last,previous)
        series.append(data)
        print(data['stem'],data['report']['count'],last['std'][3],flush=True)
    return dict(code=code,segments=series,actor=read.INIT,source=actor.digest(Path(__file__)),start=start,
                bounds=bound.tolist(),obs=read.OBS)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(118884)
    root,jobs,folder,code,end,output=sys.argv[1:]
    with torch.no_grad():
        result=run(Path(root),Path(jobs),Path(folder),code,int(end))
    with Path(output).open('x') as f:
        print(json.dumps(result,allow_nan=False,separators=(',',':'),sort_keys=True),file=f)
