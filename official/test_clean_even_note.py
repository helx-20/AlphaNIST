"""Synthetic paired counts only. No measured data, no simulators."""
import io
import contextlib
from copy import deepcopy
import numpy as np
from clean_series import cell
from clean_even_note import (N, ORIGINAL, PAIRS, CERT, TASKS, MODELS, SOURCES,
                             SCALES, CUTS, render, SEED)


def dataset(scale):
    rng=np.random.default_rng(int(44*scale))
    x=rng.choice(4,(len(MODELS),5,5,4096),p=[.996,.002,.001,.001])
    runs={}
    for i,(name,y) in enumerate(zip(MODELS,x,strict=True)):
        counts=np.bincount(y.ravel(),minlength=4).tolist()
        runs[name]=dict(counts=counts,actor=f'{i:064x}' if i else ORIGINAL,files=[{}]*5,
                        pass_target=counts[0]>=102298)
    items,pairs={},{}
    for code,ids in zip(PAIRS,SOURCES,strict=True):
        total=0
        for i,src in enumerate(ids):
            k=code+'_'+CUTS[i]
            a,b=x[src],x[i+5]
            r=cell(a.ravel(),b.ravel())
            r['by_task']={t:cell(a[:,j].ravel(),b[:,j].ravel()) for j,t in enumerate(TASKS)}
            r['by_bank']=((b==0).sum((1,2))-(a==0).sum((1,2))).tolist()
            pairs[k]=r
            total+=r['change'][0]
            items[k]=dict(pp=r['change'][0]*100/N,joint=None)
        items[code+'_average']=dict(pp=total*50/N,joint=[-.2,.2])
    return dict(scale=scale,family=9,trials=N,slots=37529,draws=5000,screen=CERT,seed=SEED,
                labels=['success','force','other_safety','timeout'],runs=runs,items=items,
                pairs=pairs,matched_initial=scale==1)


ds=[dataset(s) for _,s,_ in SCALES]
out=io.StringIO()
with contextlib.redirect_stdout(out):
    render(ds)
z=out.getvalue()
assert z.count('## 原噪声，')==z.count('## 五成噪声，')==z.count('设备差异可能')==1
assert z.count('两点平均|')==6 and z.count('区间不可估')==12
assert z.count('|双池近均分|')==4 and z.count('37,529')==1
for i in (0,1):
    for change in range(11):
        w=deepcopy(ds)
        d=w[i]
        pair=d['pairs']['even_usual_first']
        if change==0: d['draws']=90
        if change==1: d['scale']=1.5-d['scale']
        if change==2: d['runs'][MODELS[-1]]['actor']='f'*64
        if change==3: d['items']['even_start_average']['pp']+=.1
        if change==4: pair['saved']+=1
        if change==5: pair['both']+=1
        if change==6: pair['by_task'][TASKS[-1]]['change'][0]+=1
        if change==7: pair['matrix'][2][2]+=1
        if change==8: pair['by_bank'][0]+=1
        if change==9: d['runs'][MODELS[-1]]['counts'][0]+=1
        if change==10: d['runs'][MODELS[-1]]['pass_target']=True
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                render(w)
        except AssertionError:
            continue
        raise AssertionError((i,change))
print('verified two noise levels, 12 transitions, 22 negative checks')
