"""Offline frozen model, reference paths and cohort tags for the action-control experiment."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import torch
from stream_read import POLICY,FITTED,sha,locate,unit,inputs,Journal
from variance_report import CODE,MODEL,CENTER,LAW,NETS,HOLD,LOG,bind
from variance_order import FORMAL,PILOT
from variance_check import sequence
from refit_head import load_refit
from fork_head import load_frozen
from cycle_expand import denominator
from cycle_rollout import DIM

FIRST=FORMAL[0][1]
SECOND=FORMAL[1][1]
THIRD=FORMAL[2][1]
SEED=95261228
assert (FIRST,SECOND,THIRD,PILOT)==(52100,52196,52292,52910)


def split(index):
    if PILOT<=index<PILOT+4:
        return 'pilot'
    if FIRST<=index<FIRST+64:
        return 'train'
    if FIRST+64<=index<FIRST+80:
        return 'select'
    if FIRST+80<=index<SECOND:
        return 'calibrate'
    assert SECOND<=index<THIRD+96
    return 'test'


def actor_model(ckpt,device):
    from tensordict import TensorDict
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    obs=TensorDict(dict(policy=torch.zeros(2,150),perception=torch.zeros(2,2304)),batch_size=[2])
    encoder=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                                output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    noise=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
    with torch.random.fork_rng(devices=[]):
        model=SimBaModel(obs,dict(actor=['policy','perception']),'actor',8,activation='swish',
                         obs_normalization=True,encoder_cfg=encoder,distribution_cfg=noise)
    assert sha(ckpt)==POLICY
    data=torch.load(ckpt,map_location='cpu',weights_only=True)
    model.load_state_dict(data['actor_state_dict'],strict=True)
    model.eval()
    assert not model.activation_checkpointing
    assert model.distribution.std_param.shape==(8,) and (model.distribution.std_param>0.).all()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==DIM
    return model.to(device)


def frozen(jobs,work,device):
    ckpt,=(jobs/'SearchGrowplainS72U5000'/'logs/rsl_rl/nist').glob('*/model_72000.pt')
    model=actor_model(ckpt,device)
    scale,digest=denominator(ckpt,model,device)
    assert digest==POLICY
    fp=work/'streamCenter76fz20-run.pt'
    assert sha(fp)==CENTER
    centers=torch.load(fp,map_location=device,weights_only=True)
    assert centers['actor']==POLICY and centers['table']==LAW and centers['nets']==NETS
    assert centers['head']==FITTED and centers['indices']==list(range(12000,12016))
    left,right=centers['centers']
    assert left.shape==right.shape==scale.shape==(DIM,) and left.dtype==right.dtype==scale.dtype==torch.double
    old=load_frozen(work/'forkhead76.pt',FITTED,device)
    return model,old['model'],(left,right),scale


def folder_for(jobs,i):
    label,first=('Pilot',PILOT) if split(i)=='pilot' else next((k,f) for k,f in FORMAL if f<=i<f+96)
    return locate(jobs,'Judge',label,4 if first==PILOT else 96,'fz60',CODE)


def records(work,mode):
    assert mode in ('pilot','formal')
    path=work/('fv94'+mode+'.json')
    body=path.read_bytes()
    info=json.loads(body)
    assert (info['version'],info['policy'],info['center']['sha'],info['head'])==(CODE,POLICY,CENTER,FITTED)
    assert (info['table'],info['nets'],info['mode'])==(LAW,NETS,mode)
    n=4 if mode=='pilot' else 288
    base=PILOT if mode=='pilot' else FIRST
    assert info['count']==n and len(info['records'])==2*n
    assert [(r['index'],r['rank']) for r in info['records']]==[(i,k) for i in range(base,base+n) for k in (0,1)]
    return sha256(body).hexdigest(),{(r['index'],r['rank']):r for r in info['records']}


def verified(folder,rec,kind):
    """Only read the archive from the listed block. Manifest hashes bind the original storage."""
    assert kind in ('reference','pairs')
    index,rank=rec['index'],rec['rank']
    folder=Path(folder)
    stem=f'{index}-{rank}'
    path=folder/f'rows-{kind}-{stem}.pt'
    metadata=rec['rows'][kind]
    payload=path.read_bytes()
    assert len(payload)==metadata['bytes'] and sha256(payload).hexdigest()==metadata['sha']
    z=torch.load(BytesIO(payload),map_location='cpu',weights_only=True)
    assert z['rows'].shape==(metadata['rows'],2482) and z['rows'].dtype==torch.float32
    assert z['span'].shape==(metadata['paths'],)
    assert torch.isfinite(z['rows']).all()
    return z


def manifest(jobs,root,work,decision,i=None):
    """Before all three cohorts finish, reference-only training may use the completed first cohort."""
    assert i is None or split(i)=='pilot'
    mode='first' if i is None else 'pilot'
    material,seen,law,head=inputs(root,work)
    model=load_refit(work/'refitHead76.pt',MODEL,head,'cpu')
    assert model['holdout']==HOLD and sha(work/'refitLog76.json')==LOG
    assert bind(work/'trial76formal.json',decision)=='new8'
    first,n=(FIRST,96) if i is None else (PILOT,4)
    folder,cards=folder_for(jobs,first)
    result=[]
    for index in range(first,first+n):
        for rank in (0,1):
            r,z,j,rec=unit(folder,index,rank,'judge',law,material,seen,cards)
            assert r['center']==CENTER and r['refit']==MODEL and r['decision']==decision and r['source']=='new8'
            assert r['rows']==z['tape_info']
            ref=z['reference']
            from stream_evidence import reference
            reference(r,ref,j)
            rec.update(rows=r['rows'],role=split(index))
            result.append(rec)
    return dict(version=CODE,policy=POLICY,mode=mode,decision=decision,center=CENTER,records=result)


def chunk(folder,record,kind,law=None):
    a,b=record['index'],record['rank']
    stem=f'{a}-{b}'
    t=folder/f'fit-{stem}.pt'
    p=folder/f'block-{stem}.json'
    assert sha(t)==record['file'] and sha(p)==record['sha']
    f=torch.load(t,map_location='cpu',weights_only=True)
    assert f['tape_info']==record['rows']
    z=verified(folder,record,kind)
    if kind=='reference':
        ref=f['reference']
        assert torch.equal(z['keys'],ref['birth']*4096+ref['lane']) and torch.equal(z['span'],ref['steps'])
        sequence(z,torch.zeros_like(ref['birth']),ref['birth'])
        return z,ref['weight'],ref['values'],ref['steps'],None
    assert split(a) in ('test','pilot')
    sets=[row for row in f['panels'] if row['t']>=352]
    use=torch.cat([row['use'] for row in sets])
    assert len(use)==len(f['steps'])==len(f['gain'])==record['union']
    assert use.sum(0).tolist()==record['counts']
    assert torch.equal(z['prefix']+f['steps'].flatten(),z['span'])
    assert torch.equal(z['keys'],torch.arange(len(z['span'])))
    sequence(z,z['age']-z['prefix'],z['clock']-z['prefix'])
    assert law is not None
    j=Journal(f,law)
    src=[j.at(row['t'],row['src'].numpy()) for row in sets]
    w=torch.cat([torch.from_numpy(j.weight[j.slot[a]]) for a in src])
    assert w.shape==(len(use),) and (w>0.).all() and (w<2.097).all()
    assert torch.equal(z['age'][::2],torch.cat([row['ages'] for row in sets]))
    return z,w,f['gain'],f['steps'].double().mean(1),use
