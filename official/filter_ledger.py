"""Chronological calibration on actual fork opportunities, keeping all competitors."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from renew_traffic import METHODS,W,load,digest
from renew_binary import ledger,moments,total,lookup
from paired_filter import complete,features,fit,measure,group_plan

PIN='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
CYCLE='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'
RULES=('head','duration')


def sample(folder,proof,i,n,expected):
    steps=n*32
    mid=64000 if n==4000 else 512
    r=proof['ranks'][i]
    def take(tag,k):
        file=folder/(tag+'-'+str(74+i)+'.pt')
        assert digest(file)==r[k]
        return load(file)
    b=take('tree','record')
    tape=take('pool','tape')
    failed=take('coverage-tree','coverage')['rows'].numpy()
    m=tape['moves'].numpy().astype(np.int64)
    p,h,d,v=tape['selected'].numpy().T
    assert len(p)==len(m) and len(failed)==r['raw_failures']
    tick,src,dst,_,root,slot,drop,age=m[:,:8].T
    born=root//W
    w=m[:,8].copy().astype(np.int32).view(np.float32).astype(float)
    x=features(p,v,age)
    score=tape['scores'].numpy()[tick//8-1,src]
    np.testing.assert_allclose(score,w**2*h/np.maximum(8.,d),rtol=1.e-10,atol=1.e-12)
    if proof['rule']=='duration':
        np.testing.assert_allclose(h,p*(1-p),rtol=1.e-10,atol=1.e-12)
    f=b['draw_summary']
    at,cells=f['resets'].numpy().astype(np.int64).T
    law,ref=f['versions'].numpy(),b['p'].numpy()
    assert f['after']==[mid,steps]
    assert f['reset_offset']==np.searchsorted(at//W,[mid,steps],side='right').tolist()
    weight=np.empty(len(at),np.float32)
    for j,(a,e) in enumerate(zip([0,*f['reset_offset']],[*f['reset_offset'],len(at)],strict=True)):
        weight[a:e]=(ref/law[j])[cells[a:e]]
    task=b['slots']['cells'].numpy()%5
    info=ledger(at,cells,weight,task,m,failed,steps)
    keep=at//W<=steps-350
    keep[lookup(at,tick*W+dst)]=False
    ids=at[keep]
    np.testing.assert_array_equal(ids//W,info['at'])
    cuts=info.pop('at')
    kinds=info.pop('task')
    verify=moments(**info)
    assert len(ids)==expected['used'] and expected['seed']==74+i
    old=total(expected['tasks'])
    for k in verify:
        np.testing.assert_allclose(verify[k],old[k],rtol=1.e-10,atol=1.e-7)
    del b,tape,failed,at,cells,f,weight
    rows={}
    for name,start,end in [('fit',0,mid),('test',mid,steps)]:
        by_birth=(cuts>=start)&(cuts<=end-350)
        base=moments(**{k:y[by_birth] for k,y in info.items()})
        inside=complete(tick,born,start,end)
        use=lookup(ids,root[inside])
        assert info['split'][use].all() and by_birth[use].all()
        assert np.array_equal(kinds[use],task[slot[inside]])
        np.testing.assert_array_equal(w[inside],info['w'][use])
        flag=info['label'][use]==.5
        avg=info['extra'][use]
        dy=info['actual'][use]
        length=32-tick[inside]%32
        cross=np.maximum(dy-length,0)
        assert (avg>=1).all() and (2*avg-dy+age[inside]<=350).all() and (dy+age[inside]<=350).all()
        t=tick[inside]
        assert (t<end).all() and (t>=start).all() and len(np.unique(root[inside]))==len(t)
        _,nn=group_plan(t)
        data=dict(event=t+steps*i,source=src[inside],weight=w[inside],task=kinds[use],
                  d=avg,cross=cross,copy=dy,flag=flag,score=score[inside],x=x[inside])
        assert all(np.isfinite(y).all() for y in data.values())
        stats=dict(seed=i+74,first=int(born[inside].min()),last=int(born[inside].max()),
                   lists=len(nn),selected=len(t),excluded=base['split']-len(t),different=int(flag.sum()))
        rows[name]=(data,stats,base)
    return rows


def join(items,name):
    return {k:np.concatenate([r[name][0][k] for r in items]) for k in items[0][name][0]}


def study(root,n):
    assert n in (36,4000)
    prior=Path('renewBinary'+str(n)+'.json')
    controls=json.loads(prior.read_bytes())
    assert controls['updates']==n and controls['margin']==350
    data={}
    for name in RULES:
        stem=METHODS[name]+'S74U'+str(n)
        path=Path(stem+'.json')
        proof=json.loads(path.read_bytes())
        old=controls['groups'][name]
        assert digest(path)==old['proof']
        assert proof['fit']==PIN and proof['center']==CYCLE and proof['rule']==name and proof['arm']=='tree'
        assert proof['age']==72000+n and proof['entropy_on']==proof['updates']==n and not proof['solver_faults']
        data[name]=[sample(root/'target20'/'search'/stem,proof,i,n,old['ranks'][i]) for i in (0,1)]
    training=join(data['head']+data['duration'],'fit')
    model=fit(training['x'],training['flag'],training['d'])
    result={}
    for name in RULES:
        collectors=data[name]
        previous,test=[total([r[k][2] for r in collectors]) for k in ('fit','test')]
        single=[measure(q['test'][0],model,previous,q['test'][2]) for q in collectors]
        pooled=measure(join(collectors,'test'),model,previous,test)
        result[name]=dict(pre=previous,test=test,sources=[{k:h[k][1] for k in ('fit','test')} for h in collectors],
                          cards=single,pooled=pooled)
    return dict(binary=digest(prior),fit=PIN,model=model,groups=result,updates=n)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(study(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=1))
