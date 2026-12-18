"""Paired nominal success changes across identical task/row/innovation triples."""
import json
import numpy as np
from scipy.stats import binomtest
from cap_eval import ROOT,BASE,TASKS,FACTORS,digest,Path


def summarize(out,clips):
    valid=(out!=2)
    keep=valid.all(0)
    individual=[dict(n=int(m.sum()),dropped=int((~m).sum()),counts=np.bincount(x[m],minlength=4).tolist(),
                     success=float((x[m]==0).mean())) for x,m in zip(out,valid)]
    out,clips=out[:,keep],clips[:,keep]
    records=[]
    for k,factor in enumerate(FACTORS):
        tab=np.bincount(4*out[0]+out[k],minlength=16).reshape(4,4)
        gain=int(tab[1:,0].sum())
        loss=int(tab[0,1:].sum())
        records.append(dict(factor=factor,n=out.shape[1],counts=tab.sum(0).tolist(),
                            transitions=tab.tolist(),rescued=gain,lost=loss,
                            clipped_episodes=int((clips[k]>0).sum()),clipped_steps=int(clips[k].sum()),
                            clipped_by_base=np.bincount(out[0,clips[k]>0],minlength=4).tolist(),
                            delta_pp=100*(gain-loss)/out.shape[1],
                            paired_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.))
    return dict(individual=individual,matched=records,dropped=int((~keep).sum()))


def main():
    manifest={r["idx"]:r for r in json.loads(Path("scale_manifest.json").read_text())}
    tasks={}
    pool=[]
    diff=0
    for j,task in enumerate(TASKS):
        with np.load(ROOT/"caps"/f"{task}.npz") as z:
            assert z['model']==digest(BASE) and z['task']==task and z['seed']==61000640+j
            assert z['bank']==manifest[640+j]['bank']
            if not j:
                lim=z['lim']
            assert np.array_equal(lim,z['lim'])
            diff+=int(z['old_diff'])
            o,c,l=z['result'],z['clips'],z['length']
            assert o.shape==c.shape==l.shape==(3,1000)
            assert ((o>=0)&(o<=3)).all() and ((l>0)&(l<=375)&(c<=l)).all()
            assert (l[o==3]==375).all()
            for k,f in enumerate(FACTORS[1:],1):
                same=z['maxratio'][0]<=f
                assert np.array_equal(same,c[k]==0)
                assert (o[k,same]==o[0,same]).all() and (l[k,same]==l[0,same]).all()
            tasks[task]=summarize(o,c)
            pool.append((o,c))
    totals=summarize(*(np.concatenate(x,axis=1) for x in zip(*pool)))
    report=dict(order=['success','overspeed_only','unstable','timeout'],unit_action_limit=lim.tolist(),
                archived_success_disagreements=diff,overall=totals,tasks=tasks)
    print(diff,totals)
    Path("cap_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
