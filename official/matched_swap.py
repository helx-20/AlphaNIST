"""Cross two open 69k actor means and scales. Reuse the frozen small scale from 59k."""
import sys,json
from pathlib import Path
import torch
from actor_audit import network,inputs
from five_banks import BANKS,BASE
from fixed_five import SEEDS,verify
from matched_scales import ARMS,source
from noise_cross import sources,behavior,validate
from policy_probe import STD,identical
from state_risk import digest,load
from tail_swap import swap

PROOF='a71f874a704665525b45db0e84cf7d6b449e75132c015493eebf4bd1801a0e80'
FILE=Path('matchedScale77.json')
SNAP=Path('scaleJobs77.json')
CROSS={'m77op':('official','plain'),'m77po':('plain','official'),
       'm77os':('official','small'),'m77ps':('plain','small')}


def originals(root):
    assert digest(FILE)==PROOF
    rows=json.loads(FILE.read_bytes())['69']
    inputs={}
    old={}
    meta={}
    for m in ARMS:
        f,k,d,h=source(root,m,69)
        assert k==rows[m]['key'] and digest(f)==rows[m]['sha'] and h==rows[m]['summary']
        old[m]=d
        inputs[m]=f
        meta[m]=dict(key=k,sha=rows[m]['sha'],gpu=rows[m]['device'])
    assert verify(old['official'])==verify(old['plain'])
    paths,proof=sources(root)
    assert proof['selected']=='flowplain'
    inputs['small']=paths['w59']
    meta['small']=dict(key='flowplain59',sha=proof['sha']['w59'])
    states={m:load(f)['actor_state_dict'] for m,f in inputs.items()}
    for m in ARMS:
        assert states[m][STD].tolist()==rows[m]['std']
    return inputs,meta,states,old


def devices(key,meta):
    mean,scale=CROSS[key]
    # The factorial keeps the original device within each actor. Use common
    # devices for both small-scale diagnostics, whose contrast is across actors.
    return meta['official' if scale=='small' else mean]['gpu']


def item(root,key,meta,states,save=False):
    a,b=CROSS[key]
    spec=dict(key=key,mean=a,scale=b,source_mean=meta[a]['sha'],source_scale=meta[b]['sha'],proof=PROOF)
    expected=dict(diagnostic=spec,actor_state_dict=swap(states[a],states[b]))
    dest=root/'scalePair77'/key/'model_69000.pt'
    assert dest.resolve()==root.resolve()/'scalePair77'/key/dest.name
    if save and not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:
            torch.save(expected,f)
    data=load(dest)
    validate(data,expected)
    return dest,dict(**spec,sha=digest(dest),gpu=devices(key,meta)),data['actor_state_dict']


def make(root,save):
    _,meta,states,old=originals(root)
    models={}
    for k in CROSS:
        _,models[k],states[k]=item(root,k,meta,states,save)
    assert len({r['sha'] for r in (*models.values(),*meta.values())})==7
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    checks={}
    means={}
    with torch.inference_mode():
        for k,params in states.items():
            checks[k],means[k]=behavior(net,obs,params)
    for k,(a,b) in CROSS.items():
        assert identical(means[k],means[a]) and checks[k]['mean']==checks[a]['mean']
        assert checks[k]['std']==checks[b]['std'] and checks[k]['raw']!=checks[a]['raw']
    return dict(basis=PROOF,originals=meta,models=models,probe=checks,inputs=src,n=len(obs))


def job(root,host,key,seed,gpu):
    assert host=='original' and key in CROSS and seed in BANKS and gpu in (0,1)
    plan=json.loads(SNAP.read_bytes())
    assert plan['basis']==digest(FILE)==PROOF
    data=plan['models'][key]
    meta=plan['originals']
    a,b=CROSS[key]
    assert data['mean']==a and data['scale']==b and data['source_mean']==meta[a]['sha']
    assert data['source_scale']==meta[b]['sha'] and data['proof']==PROOF
    assert gpu==data['gpu'][SEEDS.index(seed)]==devices(key,meta)[SEEDS.index(seed)]
    table=root/'fiveBanks'/str(seed)
    out=root/'scalePair77'/key/'model_69000.pt'
    assert digest(out)==data['sha'] and digest(table/'bank.pt')==BANKS[seed]
    assert not any((table/(key+t)).exists() for t in ('.json','-summary.json'))
    return table,out,data['sha'],digest(SNAP),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
        print(json.dumps(make(root,sys.argv[2]=='create'),indent=2,allow_nan=False))
