"""Bind each private extension to its own pre-cooldown policy and second risk refresh."""
import torch

from refresh_fit import signature
from run_event import event
from state_risk import digest,load
from target_training import fingerprint

PARENTS={
    "growplain": {
        "job": "SearchFlowplainS66U5000",
        "actor": "c5a07719febfd5c11ef1732a0483e9a008205a7678bba0efdccfa5e6abc24670",
        "lr": 0.000050625003495952114,
        "risk": "95749f4f496d9a0919d1e759340f18462284d2e994975c5f13e3a4d296b27bde",
        "model": "7949ae5e59f2b1bd68002434c9469f31f78beb34f8c0dc6536392c0e1309abf5",
        "scores": "98a2f0fba263f4d51bf9f8286bb69efca5a186442433380131ee1aff9fa86067",
        "records": [
            "dd32298d19c94c615c386dc5325199e961ba27ac4f73f774856ae0ff82ab1a51",
            "959744e608124cab2fcc2c4f6aaab4128deac0deb356731b1fd7861d308dd3a2"
        ],
        "table": "1beb4cefb64ba216d8545936a44edfadb146d8fd201f2a5f741ae27dbe703819",
        "ratio": "52925c8f3a23dc000054e36dbf025233d13fba406d196c65caa4da10d44863c0"
    },
    "growtree": {
        "job": "SearchFlowtreeS66U5000",
        "actor": "4b89965f5a77adc405a33ff7446da945e51a63b808637493f975c1dd3aebfd5e",
        "lr": 0.00003375000233063474,
        "risk": "4818891856c1f4a8c29f996ab81d8e488ee4685c7ae21ef69b36bd69eb00cef1",
        "model": "c0d081411dd2f358ae84ff731808e5536847e22d19fb0b81a702d9f856d2e34c",
        "scores": "d69a14c7e4652504d54669547d07a7829d392e09855d03a5a4a89df80ab55542",
        "records": [
            "584722e65f603110c1417c6625e0b85fd7ed9d1c0a0f6704e8383643e1b8ce0c",
            "2620a53b45f0180bb8d3baaf98ce71b60677948196ad49bd6554fa0d9f2ed318"
        ],
        "table": "5e1747475aee989a3328a3afbc438eeb095fdbd4a85fb7fdf8a3ec7cad081f47",
        "ratio": "524c1e0a8102937848349a554785b66cd2a4bf3aa8f1e294671b3ce6d4427c93"
    }
}
REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
PILOT=60
UPDATES=7000
AGES=tuple(range(59000,65001,1000))


def parent_risk(root,name,stamp):
    entry=PARENTS[name]
    path=root/'target20'/'search'/entry['job']/'risk-128000.pt'
    assert digest(path)==entry['risk']
    result=load(path)
    meta=result['summary']
    assert meta['at']==128000 and meta['reference']==stamp==REFERENCE
    assert signature(result['model'])==meta['current']==entry['model']
    assert fingerprint([result['scores']])==meta['scores']==entry['scores']
    return result


def check_law(name,p,q,ratio):
    entry=PARENTS[name]
    assert p.shape==q.shape==ratio.shape==(262144,)
    assert p.dtype==q.dtype==torch.float64 and ratio.dtype==torch.float32
    assert fingerprint([p,q])==entry['table']
    assert torch.equal((p/q).float(),ratio)
    assert fingerprint([ratio])==entry['ratio']


def before_reset(target,name,model):
    entry=PARENTS[name]
    d=target.draw
    assert d.total==d.tick==0 and not d.at and not d.order and len(d.tables)==1
    assert signature(model)==entry['model'] and torch.equal(d.tables[0],d.q)
    check_law(name,d.p,d.q,d.ratio)
    cdf=d.q.cpu().cumsum(0)
    cdf[-1]=1.
    assert torch.equal(d.cdf.cpu(),cdf)
    target.parent_model=model
    target.origin=name
    target.proposal.update(model=entry['model'],risk=entry['risk'])
    event('GROW_TABLE',target.seed,entry['risk'],entry['table'],entry['ratio'])


def first_batch(target,slots,lineage,weight,age):
    d=target.draw
    assert d.tick==0 and d.total==4096 and not age.any() and (lineage==1).all()
    assert len(d.tape)==len(d.requests)==1
    u=d.tape[0][:4096].cpu()
    ids=torch.searchsorted(d.cdf.cpu(),u,right=True)
    assert torch.equal(target.first,ids) and torch.equal(slots.cpu(),ids)
    assert torch.equal(d.requests[0][:,0].cpu(),torch.arange(4096,device='cpu'))
    assert torch.equal(d.requests[0][:,1].cpu(),ids)
    check_law(target.origin,d.p,d.q,d.ratio)
    assert torch.equal(weight.cpu(),d.ratio.cpu()[ids])
    event('GROW_FIRST',target.seed,fingerprint([u]),fingerprint([ids]),fingerprint([weight]))


def random_stamp(device):
    state=torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.random.get_rng_state()
    return fingerprint([state])


def first_draw(call,obs,seed,tick,device):
    # No additional random sample is consumed, even on the first batch.
    before=random_stamp(device)
    actions=call(obs)
    after=random_stamp(device)
    assert actions.shape==(4096,8) and actions.device.type==device.type and before!=after
    event('GROW_ACTION',seed,tick,before,after,fingerprint([actions]))
    return actions


def first_score(feedback,net,tick,output):
    if feedback.observed==feedback.index:
        return
    assert feedback.observed+1==feedback.index and net is feedback.net
    start=feedback.cohorts[feedback.index-1].at if feedback.index else 8
    assert tick==start and signature(net.state_dict())==feedback.state
    assert output.shape==(4096,3) and torch.isfinite(output).all()
    event('GROW_SCORE',feedback.rank,tick,feedback.state,fingerprint([output[:,1]]))
    feedback.observed=feedback.index


def verify_origin(root,job,name,bank,score_table):
    """Read both original draw logs only for the two last probability vectors. No outcomes."""
    entry=PARENTS[name]
    base=root/'target20'/'search'/entry['job']
    policy,=job.glob('logs/rsl_rl/nist/*/model_58000.pt')
    assert job.name==entry['job'] and digest(policy)==entry['actor']
    state=load(policy)
    assert state['iter']==58000
    for kind in ('actor','critic'):
        assert int(state[kind+'_state_dict']['obs_normalizer.count'])==9699459072
    opt=state['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[1160020]*45
    assert [g['lr'] for g in opt['param_groups']]==[entry['lr']]
    risk=parent_risk(root,name,REFERENCE)
    p,q=score_table(bank['cells'],risk['scores'])
    check_law(name,p,q,(p/q).float())
    mode='control' if name=='growplain' else 'tree'
    for seed,sha in zip((66,67),entry['records'],strict=True):
        path=base/f'{mode}-{seed}.pt'
        assert digest(path)==sha
        doc=load(path)
        d=doc['draw_summary']
        assert doc['seed']==seed and doc['mode']==mode and d['after']==[64000,128000]
        assert torch.equal(doc['p'],p) and torch.equal(d['versions'][-1],q)
        assert torch.equal((doc['p']/d['versions'][-1]).float(),(p/q).float())
        del d,doc
    return policy
