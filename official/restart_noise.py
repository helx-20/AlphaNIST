"""Only change inference std in diagnostic copies. Paired native and 0.6 conditions."""
from pathlib import Path
import sys,json
import torch
import steady_source,return_source
from dense_scale import (inputs,network,behavior,validate,EVAL,BASE,BANKS,CARDS,SEEDS,
                         STD,identical,load,digest,HERE)
NAMES=['s84plain84','w88backmild88']
SHA=["717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa","5ca1da35e548d94c26dd6e4dac62277baefd7721932e399c617ec19581b78556"]
PLAN='9b8c9fc195652d4c716e948a233fbb2a6b7664253673414b2c1574743f14009f'
PAST={'denseScaleCheck97all.json':'a91122c6269a44e2bba7c57556b12e573ac6b4ef969a2a39e0badda5d4aabb9b','returnPoint88.json':'4301dd7e6606170d1ac7ef6482bac2e3cd7d7002bfd5dd557884510d3261b749'}
ARMS=('both',)
CELLS={'x97'+l+v+str(84+4*i):(i,rate)
       for l,rate in [('n',1.),('c',.6)] for i,v in enumerate('sr')}

def metadata(key):
    assert key in CELLS
    return Path('noiseSwap97both.json')

def endpoint(root,key):
    i,_=CELLS[key]
    p=root/'noiseSwap97'/key/f'model_{84+4*i}000.pt'
    assert p.resolve()==root.resolve()/'noiseSwap97'/key/p.name
    return p

def stamp():
    assert digest(HERE/'RETURN_NOISE_CN.md')==PLAN and digest(HERE/'evaluate.py')==EVAL
    return dict(program=digest(Path(__file__)),design=PLAN,base=EVAL,seeds=list(SEEDS),
                collectors=[digest(Path(x.__file__)) for x in (steady_source,return_source)])

def diagnostic(key):
    i,r=CELLS[key]
    return dict(key=key,name=NAMES[i],source=SHA[i],donor=SHA[1-i],multiplier=r)

def swap(key,actors):
    i,r=CELLS[key]
    a,b=actors[i],actors[1-i]
    assert a.keys()==b.keys() and all(v.shape==b[k].shape for k,v in a.items())
    out={k:v.clone() for k,v in a.items()}
    out[STD]=b[STD].clone().mul_(r)
    assert out[STD].shape==(8,) and torch.isfinite(out[STD]).all() and (out[STD]>0).all()
    return dict(diagnostic=diagnostic(key),actor_state_dict=out)

def origins(root):
    w=[]
    for i,lib in enumerate((steady_source,return_source)):
        p,t=lib.source(root,NAMES[i])
        assert t['sha']==digest(p)==SHA[i] and t['age']==(84+4*i)*1000
        assert t['entropy_on']==4000 and t['entropy_off']==0
        if i:
            assert t['parent']==SHA[0] and t['dataset']=='backmild'
        w.append((p,t))
    return w

def make(root,mode,save):
    assert mode=='both'
    torch.manual_seed(971225)
    origins2=origins(root)
    actors=[load(p)['actor_state_dict'] for p,t in origins2]
    x,sets,src=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600 and (actors[1][STD]>actors[0][STD]).all()
    model=network(x)
    result=dict(**stamp(),inputs=src,n=len(x),training=[t for _,t in origins2],models={},probe={})
    with torch.inference_mode():
        for key,(i,rate) in CELLS.items():
            expected=swap(key,actors)
            p=endpoint(root,key)
            if save and not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as fd:
                    torch.save(expected,fd)
            data=load(p)
            validate(data,expected)
            s=actors[i]
            u,v=behavior(model,x,s)
            a=data['actor_state_dict']
            m,o=behavior(model,x,a)
            assert identical(v,o) and u['mean']==m['mean'] and identical(a[STD],actors[1-i][STD]*rate)
            assert all(identical(s[k],a[k]) for k in s if k!=STD)
            result['models'][key]=dict(**diagnostic(key),sha=digest(p),gpu=CARDS)
            result['probe'][key]=dict(native=u,changed=m,sigma=s[STD].tolist(),donated=a[STD].tolist())
    return result

def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    f=metadata(key)
    info=json.loads(f.read_bytes())
    assert f.read_bytes()==(HERE/f.name).read_bytes()
    assert all(info[k]==v for k,v in stamp().items())
    assert list(info['models'])==list(CELLS)
    path=endpoint(root,key)
    y=info['models'][key]
    d=load(path)
    assert d['diagnostic']==diagnostic(key) and y==dict(**diagnostic(key),sha=digest(path),gpu=CARDS)
    assert d['actor_state_dict'][STD].tolist()==info['probe'][key]['donated']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    return folder,path,y['sha'],digest(f),BANKS[seed]

if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in ARMS and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
