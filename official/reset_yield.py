"""Offline sensitivity on held-out episodes. No simulation or policy updates."""
from pathlib import Path
import json
import sys
import torch
from state_risk import Risk, load, digest, features
from five import TASKS


def proposal(p, mode):
    n=len(p)
    if mode=='uniform':
        return torch.full_like(p,1/n)
    if mode=='beta3':
        return .2/n+.8*torch.softmax(3*p,0)
    if mode=='top10_mix':
        # Half uniform, half on the highest decile. Split cutoff ties equally.
        k=max(1,round(n*.1))
        edge=p.topk(k).values[-1]
        above=(p>edge).double()
        tie=(p==edge).double()
        top=above+tie*((k-above.sum())/tie.sum())
        return .5/n+.5*top/k
    raise ValueError(mode)


def project(tasks):
    result={}
    for mode in ('uniform','beta3','top10_mix'):
        rows={}
        for key,(p,y,length) in tasks.items():
            q=proposal(p,mode)
            assert (q>0).all() and abs(float(q.sum())-1)<1.e-8
            f=float(q@y)
            t=float(q@length)
            rows[key]=dict(fail_rate=f,mean_steps=t,fail_per_10k=1e4*f/t,
                           relative_ess=float(1/(len(q)*q.square().sum())))
        # Equal task probabilities per reset. Charge through first terminal only.
        result[mode]=dict(tasks=rows,fail_per_10k=1e4*sum(r['fail_rate'] for r in rows.values())/
                          sum(r['mean_steps'] for r in rows.values()))
    return result


@torch.no_grad()
def main(prefix):
    torch.set_num_threads(4)
    model=load(prefix.with_suffix('.pt'))
    net=Risk()
    net.load_state_dict(model['model'])
    net.eval()
    folder=prefix.with_name(prefix.name+'-diag')
    data=json.loads((folder/'index.json').read_text())
    assert data['bank']==model['summary']['banks'][2]==digest(folder/'bank.pt')
    pieces=[]
    for row in data['trials']:
        d=load(folder/f"batch-{row['seed']}.pt")
        assert row==d['row'] and row['sha']==model['summary']['sha'] and not row['excluded']
        i=d['offsets'][:-1]
        m=d['mesh'][i]
        x=features(d['policy'][i],d['tables'],m,d['poses'][i])
        p=net(x).softmax(1)[:,1]
        pieces.append(torch.stack((p.double(),d['failed'].double(),d['offsets'].diff().double(),m.double())))
    p,y,t,m=torch.cat(pieces,1)
    tasks={}
    for key,idx in zip(TASKS,(6,14,13,8,19),strict=True):
        mask=m==idx
        assert len(data["trials"]) in (4,8) and mask.sum()==512*len(data["trials"])
        tasks[key]=p[mask],y[mask],t[mask]
    print(json.dumps(project(tasks),allow_nan=False,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
