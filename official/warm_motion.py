"""Compare movement of policies on the same held-out CPU inputs. No changes to training or evaluation."""
import json
import sys
from pathlib import Path
import torch
from actor_audit import inputs,network,inference,shifts,differences
from state_risk import load,digest
from dose_source import BASE
import seven_source,bend_source

ARMS=[('q92stepwise92','by','gsy',seven_source,92000,'bf8e59b874a296db42d0d5fe58ce23b8156eb13caf738e09bd864475f988ff5c'),
      ('b116bendw113','bx','gsx',bend_source,113000,'f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5')]


def compare(root,records):
    torch.manual_seed(135140)
    obs,g,c=inputs(root,BASE)
    net=network(obs)
    data=json.loads(records.read_bytes())
    assert set(data)=={'by','gsy','bx','gsx'}
    out={}
    for label,b,r,origin,t,base in ARMS:
        src,s=origin.source(root,label)
        assert digest(src)==s['sha']==base
        assert s['age']==t
        a=load(src)['actor_state_dict']
        start=inference(net,obs,a)
        states={}
        rows={}
        for v in (b,r):
            m=data[v]
            step=m['updates']
            assert step in (1000,2000) and m['steps']==262144*step
            assert m['parent']==base and m['score']=='-'
            assert m['method']==('base' if v==b else 'rows')
            assert m['screen']=='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
            assert m['checkpoint']['iteration']==t+step
            assert m['checkpoint']['adam']==20*(t+step+1)
            f=root/'clean132'/'models'/(m['checkpoint']['sha']+'.pt')
            assert digest(f)==m['checkpoint']['sha']
            pkt=load(f)
            assert pkt['iter']==t+step
            cur=pkt['actor_state_dict']
            assert int(cur['obs_normalizer.count'])-int(a['obs_normalizer.count'])==m['steps']
            y=inference(net,obs,cur)
            z=inference(net,obs,cur,normalizer=a)
            delta=differences(start,y,z,g)
            std=(y[1]/start[1]).tolist()
            assert y[0].shape==start[0].shape and len(std)==8
            states[v]=y
            rows[v]=dict(sha=digest(f),lr=m['checkpoint']['lr'],ratio=std,
                         normalized=shifts(a,cur),changes=delta,
                         std_min=min(std[:7]),std_max=max(std[:7]))
        assert data[b]['updates']==data[r]['updates']
        distance={}
        for k,mask in g.items():
            p,q=[(states[m][0][mask,:7]-start[0][mask,:7])/start[1][:7] for m in (b,r)]
            i=p.square().mean()
            j=q.square().mean()
            cross=(p*q).mean()
            rms=(p-q).square().mean().sqrt()
            assert abs(float(rms**2-(i+j-2*cross)))<1.e-9 and min(i,j)>0
            distance[k]=dict(cos=float(cross/(i*j).sqrt()),rms=float(rms),n=int(mask.sum()))
        out[label]=dict(sha=base,source_std=start[1].tolist(),arms=rows,distance=distance)
    return dict(probe=c,receipt=digest(records),panels=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
