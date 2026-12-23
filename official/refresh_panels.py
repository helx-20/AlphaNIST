"""Re-score the same held-out training starts before and after *both* updates.

These are retrospective classifier diagnostics, not extra policy evaluations.
Each retained terminal path contributes one uniformly chosen observation.
"""
import json
from pathlib import Path
import sys

import torch
from refresh_fit import samples,quality,stats
from refresh_samples import schedule,validate
from refresh_transfer import models
from state_risk import digest,load


def ranked(score,task,weight):
    """Exactly one percent of each task's mass, including the fractional boundary."""
    take=torch.zeros_like(weight)
    for i in range(5):
        ids=torch.where(task==i)[0]
        assert len(ids)
        j=ids[score[ids].argsort(descending=True,stable=True)]
        quota=weight[j].sum()*.01
        take[j]=torch.minimum((quota-weight[j].cumsum(0)+weight[j]).clamp_min(0),weight[j])
        assert abs(float(take[j].sum()-quota))<1.e-6
    return take


def remaining(meta):
    length,age=meta[:,3].long(),meta[:,4].long()
    left=length-1-age
    assert (left>=0).all()
    # One disjoint partition, plus descriptive indicators of early observations and short episodes.
    return dict(terminal=left==0,next_1_5=(left>0)&(left<=5),
                next_6_24=(left>5)&(left<=24),later=left>=25,
                first_five_frames=age<5,short_episode=length<=5,
                first_frame=age==0,one_step_episode=length==1,
                positive_age_lead_six=(age>0)&(left>=6))


@torch.no_grad()
def detail(net,x,m):
    t=m[:,7]
    y=m[:,5].long()
    w=m[:,6].float()/12
    q=quality(net,x,y,w,t)
    logits=torch.cat([net(batch) for batch in x.split(8192)]).double()
    prob=logits.softmax(1)
    w=w.double()
    pick=ranked(prob[:,1],t,w)
    safe=(y==1)
    assert abs(float(pick[safe].sum()/w[safe].sum())-q['coverage'])<1.e-12
    def part(mask):
        c=mask&safe
        total=float(w[c].sum())
        hit=float(pick[c].sum())
        return dict(paths=int(c.sum()),mass=total,hit=hit,coverage=hit/total if total else None)
    by_time={k:part(mask) for k,mask in remaining(m).items()}
    joint={k:float(pick[y==j].sum()) for j,k in enumerate(('clean','safety','timeout'))}
    for measure in ('hit','mass'):
        estimate=sum(row[measure] for row in list(by_time.values())[:4])
        assert abs(estimate-float((pick if measure=='hit' else w)[safe].sum()))<1.e-6
    assert abs(sum(joint.values())-float(w.sum())*.01)<1.e-6
    observed=[float(w[y==i].sum()/w.sum()) for i in range(3)]
    predicted=[float((w@col)/w.sum()) for col in prob.T]
    return dict(quality=q,safety_by_time=by_time,selected=joint,
                observed=observed,predicted=predicted),pick


def change(a,b,m):
    y=m[:,5]
    assert torch.all(a>=0) and torch.all(b>=0)
    def row(mask):
        old,now=a[mask],b[mask]
        return dict(kept=float(torch.minimum(old,now).sum()),
                    removed=float((old-now).clamp_min(0).sum()),added=float((now-old).clamp_min(0).sum()))
    out={k:row(y==j) for j,k in enumerate(('clean','safety','timeout'))}
    assert abs(sum(r['removed']-r['added'] for r in out.values()))<1.e-6
    return out


def run(root):
    networks,hashes=models(root,2)
    folder=root/'target20/search/RefreshMeanS68U5000'
    out=[]
    for c,pre,post in zip(schedule(5000),('base','at55'),('at55','at57'),strict=True):
        rep=json.loads((folder/f'risk-{c.at}.json').read_bytes())
        assert rep['at']==c.at and rep['previous']==hashes[pre]['parameters']
        assert rep['current']==hashes[post]['parameters']
        assert rep['threads']==4
        torch.set_num_threads(rep['threads'])
        parts=[]
        for j,path in enumerate(samples(folder,c.at)):
            source=rep['sources'][j]
            assert digest(path)==source['sha'] and j==source['rank']
            d=load(path)
            assert d['rank']==j and d['network']==rep['previous']
            held=validate(d,c)
            assert stats(d['meta'][held],j)==source['held']
            assert stats(d['meta'][~held],j)==source['train']
            parts.append((d['x'][held],d['meta'][held]))
            del d
        x,m=[torch.cat(z) for z in zip(*parts)]
        del parts
        metrics={}
        ranks={}
        for name,net in networks.items():
            metrics[name],ranks[name]=detail(net,x,m)
        assert rep['before']==metrics[pre]['quality'] and rep['after']==metrics[post]['quality']
        shifts={f'{a}_to_{b}':change(ranks[a],ranks[b],m)
                for a,b in (('base','at55'),('at55','at57'),('base','at57'))}
        out.append(dict(at=54000+c.at//32,paths=len(m),sources=[s['sha'] for s in rep['sources']],
                        metrics=metrics,changes=shifts))
    return dict(diagnostic_only=True,models=hashes,held=out)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
