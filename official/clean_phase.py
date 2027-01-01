"""Exact conditional variances, integrated over offsets at fixed parameters.

Report marginal sample noise in a frozen Adam first moment. Both ranks have
the same number of independent quartets and are averaged with equal weights.
"""
import json
from pathlib import Path
import re
import sys

import torch

from clean_review import sha, fields
from test_clean_gram import check, CUTS
from phase_moment import phase_moment

METHODS=('phase','shuffle','repeat')


def summarize(run,step):
    results=[]
    for rank in (80,81):
        f=run/f'quartets-{rank}-{step}.pt'
        z=torch.load(f,map_location='cpu',weights_only=True)
        row=check(z,rank,step)
        q=z['gram']
        n=z['counts'].long()
        r=phase_moment(q,n)
        div=len(q)**2
        d={m:dict(m20=float(r[m]['m20'].sum()/div),
                  prefix=(r[m]['prefix'].sum(0)/div).tolist()) for m in METHODS}
        assert all(abs(d[k]['prefix'][0]-float(row[i]))<1.e-8
                   for i,k in enumerate(('repeat','phase')))
        assert abs(d['phase']['prefix'][0]-d['shuffle']['prefix'][0])<1.e-9
        assert all(d[m]['prefix'][-1]==0 for m in METHODS)
        results.append(dict(rank=rank,hash=sha(f),stats=d,exposure=row.tolist()))
    pair={}
    for m in METHODS:
        a,b=[t['stats'][m] for t in results]
        pair[m]=dict(prefix=[(u+v)/4 for u,v in zip(a['prefix'],b['prefix'],strict=True)],
                     m20=(a['m20']+b['m20'])/4)
    return dict(update=step,ranks=results,combined=pair)


def all_rows(home,tag,up_to,version):
    torch.set_num_threads(2)
    match=re.fullmatch(r'Clean(Rows|Both|Turn)gGrowplainS80U([0-9]+)',tag)
    assert match and int(match[2])>=up_to and up_to in CUTS
    work=home/'work/NIST-official'
    assert (home/'work/jobs'/tag/'code.commit').read_text().strip()==version
    path=home/'training/target20/search'/tag
    log=(work/(tag+'.log')).read_text()
    events=fields(log,'CLEAN_QUARTETS')
    cut=[u for u in CUTS if u<=up_to]
    assert sorted((int(k),int(u)) for k,u in events if int(u)<=up_to)==[(k,u) for k in (80,81) for u in cut]
    points=[summarize(path,u) for u in cut]
    result={}
    for m in METHODS:
        values=[x['combined'][m] for x in points]
        means=[sum(a)/len(a) for a in zip(*[d['prefix'] for d in values],strict=True)]
        result[m]=dict(m20=sum(v['m20'] for v in values)/len(values),prefix=means)
    base=result['repeat']
    return dict(tag=tag,updates=cut,code=version,points=points,average=result,
                ratio_m20=result['phase']['m20']/base['m20'],
                ratio_first=result['phase']['prefix'][0]/base['prefix'][0],
                condition='Frozen weighted policy gradients including entropy. Each group has one independent uniform phase or permutation. Beta1 0.9. No claim on Adam updates.')


if __name__=='__main__':
    print(json.dumps(all_rows(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]),
                     allow_nan=False,sort_keys=True))
