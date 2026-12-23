"""Compare the two entropy arms on the exact same archived 9,600 inputs."""
import json
import math
from pathlib import Path
import sys

import torch
from actor_audit import inference,inputs,network
from five_banks import BASE,OLD,locate
from guard import limits
from joint_compare import verified
from joint_drift import changes
from light_report import checkpoint
from long_suite import BONUS,PLAIN,PLAIN_PROOF
from state_risk import digest,load
from update_spacing import ends,lr,moving


def exceed(mu,sd,bound):
    """Expected clipping of one Gaussian action given each fixed input."""
    assert mu.ndim==2 and mu.shape[1]==8 and sd.shape==(8,) and bound.shape==(7,)
    assert (sd>0).all() and (bound>0).all() and torch.isfinite(mu).all() and torch.isfinite(sd).all()
    mean=mu[:,:7]
    scale=sd[:7]*math.sqrt(2)
    high=.5*torch.erfc((bound-mean)/scale)
    low=.5*torch.erfc((bound+mean)/scale)
    q=high+low
    assert ((q>=0)&(q<=1+1e-12)).all()
    return dict(positive=(mean>bound).sum(0).tolist(),negative=(mean< -bound).sum(0).tolist(),
                probability=q.mean(0).tolist(),any_arm=float((1-(1-q).prod(1)).mean()))


def sequence(root,stem,net,obs,uniform):
    assert stem in (PLAIN,BONUS)
    entropy=.006 if stem==BONUS else 0.
    p=Path(stem+'.json')
    log=p.with_suffix('.log')
    report=json.loads(p.read_bytes())
    if stem==PLAIN:
        assert digest(p)==PLAIN_PROOF
    assert report['stem']==stem and report['entropy']==entropy and not report['solver_faults']
    assert report['start']==OLD and report['log']==digest(log) and report['updates']==5000
    start,sha,_=locate('original','ordinary')
    assert sha==OLD
    parent=checkpoint(start,1000,0.)
    initial,rates=ends(log.read_text().splitlines(),lr(verified(log,59000,offset=1000)),5000)
    assert initial==lr(start)==report['initial_lr']
    assert [m['updates'] for m in report['trace']]==list(range(1200,6001,200))
    times=[54000+200*j for j in range(26)]
    files=[start]+[verified(log,t,offset=1000) for t in times[1:]]
    hashes=[sha]+[r['sha'] for r in report['trace']]
    out=[]
    frames=[]
    boundary=limits('cpu',.9).double()
    for i,(t,model,h) in enumerate(zip(times,files,hashes,strict=True)):
        cfg=parent if not i else checkpoint(model,t-53000,entropy)
        assert h==cfg['sha']
        net_out=inference(net,obs,load(model)['actor_state_dict'])
        m,s=net_out
        assert s.tolist()==cfg['std']
        at=exceed(m[uniform],s,boundary)
        point=dict(iteration=t,sha=h,sd=s.tolist(),arm_std=cfg['arm_std'],actual=at)
        if i:
            assert rates[i*200-1]==lr(model)
            point['lr']=float(rates[i*200-1])
            point['shift']=moving(out[-1],net_out,out[0][1],uniform)
            point['at_initial_scale']=exceed(m[uniform],out[0][1],boundary)['probability']
        frames.append(point)
        out.append(net_out)
    mu,sigma=[torch.stack(seq) for seq in zip(*out,strict=True)]
    detail=changes(mu[:,uniform],sigma)
    return dict(source=digest(p),frames=frames,drift=detail),mu[:,uniform],sigma


def run(root,baseline=False):
    torch.manual_seed(75156)
    inputs_all,groups,sources=inputs(root,BASE)
    mask=groups['uniform']
    assert mask.sum()==9600
    net=network(inputs_all)
    control,mu0,sd0=sequence(root,PLAIN,net,inputs_all,mask)
    old=json.loads(Path('jointDrift56.json').read_bytes())
    assert old['sources']==sources and old['models']['plain']['uniform']==control['drift']
    if baseline:
        return dict(checked=26,source=control['source'],first=control['frames'][0],last=control['frames'][-1])
    bonus,mu1,sd1=sequence(root,BONUS,net,inputs_all,mask)
    assert torch.equal(mu0[0],mu1[0]) and torch.equal(sd0[0],sd1[0])
    pair=Path('entropyPair5000.json')
    chosen=json.loads(pair.read_bytes())
    assert chosen['records']==[control['source'],bonus['source']]
    assert chosen['matched_first_slots']==8192
    boundary=limits('cpu',.9).double()
    diagnostics=[]
    for i in range(1,26):
        # Actor/normalization and diagonal scale both vary. Hold one fixed at a time.
        p00,p01,p10,p11=[exceed(m[i],s[i],boundary)['probability'][6]
                         for m in (mu0,mu1) for s in (sd0,sd1)]
        assert p00==control['frames'][i]['actual']['probability'][6]
        assert p11==bonus['frames'][i]['actual']['probability'][6]
        actor=.5*((p11-p01)+(p10-p00))
        scale=.5*((p11-p10)+(p01-p00))
        assert abs((p11-p00)-(actor+scale))<1.e-12
        diagnostics.append(dict(iteration=54000+200*i,off_off=p00,off_on=p01,on_off=p10,on_on=p11,
                                actor=actor,scale=scale,interaction=p11-p10-p01+p00))
    return dict(sources=sources,uniform=int(mask.sum()),limits=boundary.tolist(),training=digest(pair),
                off=control,on=bonus,j7=diagnostics)


if __name__=='__main__':
    assert sys.argv[2] in ('baseline','pair')
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='baseline'),indent=2,allow_nan=False))
