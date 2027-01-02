"""Read four native arms at fixed inputs with observation and noise substitution diagnostics."""
from pathlib import Path
import sys,json,itertools
import torch
from warm_axes import axes
from warm_motion import BASE,inputs,network,inference,load,digest,bend_source
from ranked_scale import ARMS,AGES,ORIGINAL,LAUNCH,FULL,source


def metric(d,e):
    a=d.flatten()
    b=e.flatten()
    assert d.shape==e.shape==(9600,7) and a.norm()>0 and b.norm()>0
    c=a@b/a.norm()/b.norm()
    return dict(cos=float(c),rms=float((a-b).square().mean().sqrt()))


def one(root,record,ages,keys):
    assert set(keys)<=set(ARMS) and set(ages)<=set(AGES)
    torch.manual_seed(140247)
    obs,mask,probe=inputs(root,BASE)
    model=network(obs)
    pick=mask['uniform']
    assert int(pick.sum())==9600
    def output(a,p=None):
        mu,sd=inference(model,obs,a,normalizer=p)
        return mu[pick],sd
    p,c=bend_source.source(root,'b116bendw113')
    assert c['sha']==digest(p)==ORIGINAL and c['age']==113000
    own=load(p)['actor_state_dict']
    ref=output(own)
    norm=ref[1][:7]
    def delta(r):
        return (r[0]-ref[0])[:,:7]
    out=dict(base=ORIGINAL,source_sd=ref[1].tolist(),probe=probe,inputs=9600,records={})
    a0=json.loads(record.read_bytes())
    assert set(a0)==set(keys)
    out['trace']=digest(record)
    for v in keys:
        q=a0[v]
        assert q['parent']==ORIGINAL and q['age']==113000 and q['sha_launch']==LAUNCH[v]
        assert q['version']==ARMS[v][2] and q['screen']==FULL and q['start']==out['source_sd']
        assert q['updates']==max(ages)*1000-113000
        assert len(q['series'])==q['updates']//200
        assert all(x['iteration']==113000+200*i and x['adam']==20*(x['iteration']+1)
                   and 0<x['lr']<1 and len(x['sd'])==8 and min(x['sd'])>0
                   for i,x in enumerate(q['series'],1))
    for age in ages:
        changes={}
        rows={}
        for v in keys:
            act,header,r=source(root,'wide'+v+'n'+str(age))
            q=a0[v]
            assert r['run']==q['run']
            trace=q['series'][(age-113)*5-1]
            assert all(trace[k]==r['checkpoint'][k] for k in ('iteration','sha','adam','lr','tail'))
            assert header['source']==trace['sha']
            cur=output(act)
            alt=output(act,own)
            assert cur[1].tolist()==alt[1].tolist()==trace['sd']
            z=axes(ref,cur)
            assert z['sd']==trace['sd']
            changes[v]=delta(cur)
            shift=delta(alt)
            normalization=changes[v]-shift
            def rms(t):
                return float(t.square().mean().sqrt())
            rows[v]=dict(sha=trace['sha'],proof=header['proof'],steps=r['steps'],**z,
                         lr=trace['lr'],norm_only=rms(normalization),fixed_norm=rms(shift),
                         cos_norm=metric(changes[v],shift)['cos'],
                         scaled_norm_only=rms(normalization/norm),
                         scaled_fixed_norm=rms(shift/norm))
        pair={a+'_'+b:dict(raw=metric(changes[a],changes[b]),
                              scaled=metric(changes[a]/norm,changes[b]/norm))
              for a,b in itertools.combinations(keys,2)}
        out['records'][age]=dict(arms=rows,pair=pair)
    return out


if __name__=='__main__':
    root,d=map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    assert mode in ('preview','formal','six')
    torch.set_num_threads(2)
    with torch.inference_mode():
        result=one(root,d,AGES if mode!='preview' else (115,),
                   tuple(ARMS) if mode=='formal' else (('gsza','gdza') if mode=='six' else ('gsza',)))
    print(json.dumps(result,indent=2,allow_nan=False))
