"""Adversarial changes to the donor, startup law, entropy and later reset records."""
import sys
from pathlib import Path
import torch
from cool_state import MATCH,MATCH_ENTROPY,LAG,TRAIN,spec,trace,BANK
from flat_source import TABLE,RATIO
from grow_source import PARENTS
from match_proof import uniform_table,draws
from test_cool_state import stream


def rejects(fn,*args):
    try:
        fn(*args)
    except (AssertionError,ValueError):
        return
    raise AssertionError('invalid proof accepted')


def check_trace():
    risk=PARENTS['growplain']
    lag=spec('lagclose',40)[-1]
    raw=stream('reclose').replace(TRAIN,LAG).replace('SearchGrowplainS','SearchLagcloseS')
    for k in ('table','ratio','risk','model'):
        raw=raw.replace(risk[k],lag[k])
    ok=trace(raw.encode(),'lagclose',40)
    assert ok['table']==lag['table'] and ok['entropy']==0. and ok['start']==risk['actor']
    for k in ('table','ratio','risk','model'):
        rejects(trace,raw.replace(lag[k],risk[k],1).encode(),'lagclose',40)
    rejects(trace,raw.encode(),'reclose',40)
    for kind,entropy in (('matchopen',.006),('matchclose',0.)):
        assert MATCH_ENTROPY[kind]==entropy
        tag,name,seeds,base,entry=spec(kind,40)
        assert (name,seeds,base)==(kind,(68,69),58000)
        assert entry['table']==TABLE and entry['ratio']==RATIO
        assert entry['donor_table']==risk['table'] and entry['donor_ratio']==risk['ratio']
        assert entry['actor']==risk['actor'] and entry['model']==risk['model']
        old=stream('reclose')
        raw=old.replace(TRAIN,MATCH).replace('SearchGrowplainS68U40',tag)
        raw=raw.replace(risk['table'],TABLE).replace(risk['ratio'],RATIO)
        raw=raw.replace('0.9 0.0 0.01',f'0.9 {entropy} 0.01')
        for s in seeds:
            raw=raw.replace(f'{tag} {s} 0.0 40',f'{tag} {s} {entropy} 40')
            for step in range(1,41):
                v=f'POOL_UPDATE {s} {step} '
                raw=raw.replace(v+'0.0 ',v+str(entropy)+' ')
        report=trace(raw.encode(),kind,40)
        assert report['entropy']==entropy and report['age']==58040 and report['table']==TABLE
        assert report['code']==MATCH and report['method']==kind
        for key,new in ((TABLE,risk['table']),(RATIO,risk['ratio']),(MATCH,TRAIN),(risk['model'],BANK),
                        (risk['actor'],BANK),(risk['job'],'SearchFlatplainS66U5000'),
                        ('GROW_TABLE 69 ','GROW_TABLE 68 '),('age_zero','random_age'),
                        (f'POOL_UPDATE 69 29 {entropy} ',f'POOL_UPDATE 69 29 {.006-entropy} '),
                        ('STAGED ','FLOW_READY 0 32000\nSTAGED ')):
            assert key in raw and key!=new
            rejects(trace,raw.replace(key,new,1).encode(),kind,40)
        rejects(trace,old.encode(),kind,40)
        rejects(trace,raw.encode(),'reclose',40)


def realistic(root,review):
    from pool_catalog import check,score_table
    from state_risk import digest,load
    record=PARENTS['growplain']
    bank=check(root,BANK)
    f=review/'target20'/'search'/record['job']/'risk-128000.pt'
    assert digest(f)==record['risk']
    p,q=score_table(bank['cells'],load(f)['scores'])
    entry=spec('matchclose',40)[-1]
    u=uniform_table(p,q,entry)
    rejects(uniform_table,p,u,entry)
    rejects(uniform_table,p,q,dict(entry,donor_ratio=RATIO))
    for seed in (68,69):
        v=torch.rand(81000,dtype=torch.float64,generator=torch.Generator().manual_seed(760000+seed))
        v[4096:4100]=torch.tensor([0.,1./262144,.5,1.-2**-53],dtype=torch.float64)
        ids=(v*262144).long()
        pos=torch.stack((torch.arange(len(v)),ids),dim=1).int()
        s=dict(uniforms=v,after=[],total=len(v),resets=pos,seed=760000+seed,versions=u[None])
        rec=dict(p=p,q=u,draw_summary=s,first=ids[:4096].clone(),seed=seed)
        assert len(draws(rec,p,u,seed))==3
        for bad in [dict(rec,q=q),dict(rec,first=rec['first'].roll(1)),
                    dict(rec,draw_summary=dict(s,after=[1])),
                    dict(rec,draw_summary=dict(s,versions=q[None]))]:
            rejects(draws,bad,p,u,seed)
        pos[-1,1]^=1
        rejects(draws,rec,p,u,seed)


if __name__=='__main__':
    torch.set_num_threads(2)
    check_trace()
    if len(sys.argv)>1:
        a,b=sys.argv[1:]
        realistic(Path(a),Path(b))
    print('matched restart proof checks passed')
