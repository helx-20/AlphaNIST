"""Only change inference std in diagnostic copies. Match P and M at 88k to the initial 84k std."""
from pathlib import Path
import sys,json
import torch
import steady_source,dense_source
from dense_scale import (inputs,network,behavior,validate,EVAL,BASE,BANKS,CARDS,SEEDS,
                         STD,identical,load,digest,HERE)
NAMES=['s84plain84','w88plain88','w88mildbag88']
SHA=['717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa','744d182073984e311dd5089c8967797c3368c355c62cd30c828734ff42c819af','c857d77cd8beebfa0bb810d10729d6e911e3427a2e67caafa82cb41977b28819']
PLAN='9c9f6c98b39b7224900f889b32151bd79e3b217bdde4339e63211f3c6d24792d'
PAST={'denseScaleCheck97all.json':'a91122c6269a44e2bba7c57556b12e573ac6b4ef969a2a39e0badda5d4aabb9b','returnPoint88.json':'4301dd7e6606170d1ac7ef6482bac2e3cd7d7002bfd5dd557884510d3261b749'}
ARMS=('both',)
CELLS={'y97p88':(1,1.),'y97m88':(2,1.)}

def metadata(key):
    assert key in CELLS
    return Path('noiseCommon97both.json')

def endpoint(root,key):
    i,_=CELLS[key]
    p=root/'noiseCommon97'/key/'model_88000.pt'
    assert p.resolve()==root.resolve()/'noiseCommon97'/key/p.name
    return p

def stamp():
    assert digest(HERE/'COMMON_NOISE_CN.md')==PLAN and digest(HERE/'evaluate.py')==EVAL
    return dict(program=digest(Path(__file__)),design=PLAN,base=EVAL,seeds=list(SEEDS),
                collectors=[digest(Path(x.__file__)) for x in (steady_source,dense_source)])

def diagnostic(key):
    i,r=CELLS[key]
    return dict(key=key,name=NAMES[i],source=SHA[i],donor=SHA[0],multiplier=r)

def swap(key,actors):
    i,r=CELLS[key]
    a,b=actors[i],actors[0]
    assert a.keys()==b.keys() and all(v.shape==b[k].shape for k,v in a.items())
    out={k:v.clone() for k,v in a.items()}
    out[STD]=b[STD].clone().mul_(r)
    assert out[STD].shape==(8,) and torch.isfinite(out[STD]).all() and (out[STD]>0).all()
    return dict(diagnostic=diagnostic(key),actor_state_dict=out)

def origins(root):
    w=[]
    for i,lib in enumerate((steady_source,dense_source,dense_source)):
        p,t=lib.source(root,NAMES[i])
        assert t['sha']==digest(p)==SHA[i] and t['age']==(88000 if i else 84000)
        assert t['entropy_on']==4000 and t['entropy_off']==0
        if i:
            assert t['parent']==SHA[0] and t['dataset']==('plain' if i==1 else 'mildbag')
        w.append((p,t))
    return w

def make(root,mode,save):
    assert mode=='both'
    torch.manual_seed(978830)
    origins2=origins(root)
    actors=[load(p)['actor_state_dict'] for p,t in origins2]
    x,sets,src=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600 and all(not identical(a[STD],actors[0][STD]) for a in actors[1:])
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
            assert identical(v,o) and u['mean']==m['mean'] and identical(a[STD],actors[0][STD]*rate)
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
