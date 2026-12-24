"""Read-only replay of pre-32 candidates and periodic original-lane forecasts."""
import sys,json
import numpy as np
import torch
from pathlib import Path
from renew_access import worker,digest,W,METHODS,TASKS

BANDS=[.5,.90,.99]
AGES=[8,16,24]
P_BINS=[.005,.02,.05,.1,.25,.5]
OUTPUT=['exposed','early_safety','safety','timeout','forecast_sum','ends_32_after']
TECH=['all','weighted_score','score_divided_by_weight_sq','initial_score']
FORK=['neither','lost','new','retained']


def select(score,live,limit):
    return live[np.argsort(-score,kind='stable')[:limit]]


def sharp(remaining,sf):
    assert np.all(remaining>=1)
    return sf&(remaining<=32)


def reduce(x,n,u):
    return np.bincount(x,weights=u,minlength=n)


class Probe:
    def law(self,q):
        # q is strictly affine in the two-worker average initial risk, equal scores stay together.
        assert len(q)==262144 and np.isfinite(q).all() and (q>0).all()
        self.borders=np.quantile(q,BANDS)
        self.band=np.searchsorted(self.borders,q,side='right')
        self.initial=q
        self.qcount=np.bincount(self.band,minlength=4)

    def start(self,keep,birth,label,task,slot,dur,w,tape,steps):
        self.keep,self.birth,self.dur,self.y,self.w=keep,birth,dur,label,w
        self.task=task[slot]
        self.band=self.band[slot]
        self.initial=self.initial[slot]
        self.panels=tape['panels']
        self.chunks=[]
        # table of all first eligible times in each 8-step bin and each top-20 set
        self.counts=np.zeros((3,4,2,8*5*4,2),dtype=np.float64)
        self.ext=np.zeros(len(keep),np.int8)
        self.cutoffs=np.zeros(4,np.int64)
        self.cover=np.zeros((4,5,4,2),np.float64)
        self.steps=steps
        m=keep&(label==1)
        for i,t in enumerate([*AGES,32]):
            first=(birth[m]+t+7)//8*8-birth[m]
            a=self.task[m]
            gap=dur[m]-first
            for j,f in enumerate([np.ones(len(a),bool),gap>=1,gap>=6,gap>=16]):
                for k,v in enumerate([None,w[m][f].astype(float)]):
                    self.cover[i,:,j,k]=reduce(a[f],5,v)

    def add(self,t,q,b,stop,ids,z,k,original,fresh):
        # Lane q is indexed BEFORE selection. Half-weight originals and copies cannot compete.
        limit=min(20,fresh//2)
        young=np.flatnonzero((b>=8)&(b<32)&(stop[q]>=t))
        if t%3200==0:
            v=self.panels[t]
            a=np.r_[young,ids]
            slots=q[a]
            assert self.keep[slots].all() and len(np.unique(slots))==len(a)
            np.testing.assert_array_equal(v['age'].numpy()[a],b[a])
            np.testing.assert_array_equal(v['weight'].numpy()[a],self.w[slots])
            p=v['p'].numpy()[a]
            assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
            self.chunks.append((slots,b[a],p,t))
        allids=np.sort(np.r_[young,ids])
        pick=q[select(z[allids],allids,limit)]
        assert len(pick)>=k
        assert set(pick[self.birth[pick]<=t-32]).issubset(set(original))
        self.ext[pick]+=1
        self.cutoffs+=[len(pick),len(original),int((self.birth[pick]>t-32).sum()),len(pick)-k]
        for j,age in enumerate(AGES):
            a=young[(b[young]>=age)&(b[young]<age+8)]
            r=q[a]
            x=z[a]
            bins=(((b[a]-age)*5+self.task[r])*4+self.band[r])
            early=((self.y[r]==1)&(self.dur[r]<=32)).astype(np.int64)
            key=bins*2+early
            seq=np.arange(len(a))
            for m,ix in enumerate([seq,select(x,seq,limit),
                                   select(x/(self.w[r].astype(float)**2),seq,limit),
                                   select(self.initial[r],seq,limit)]):
                u=ix[self.keep[r[ix]]]
                self.counts[j,m,0]+=reduce(key[u],320,None).reshape(160,2)
                self.counts[j,m,1]+=reduce(key[u],320,self.w[r[u]].astype(float)).reshape(160,2)

    def finish(self,split):
        keep=self.keep
        assert self.ext.max()<=4 and int(self.ext.sum())==self.cutoffs[0]
        assert self.cutoffs[1]==split.sum()
        a=split[keep].astype(np.int32)+2*(self.ext[keep]>0)
        u=self.y[keep].copy()
        u[(u==1)&(self.dur[keep]>32)]=3
        x=(self.task[keep]*4+u)*4+a
        self.mix=np.stack([reduce(x,80,t).reshape(5,4,4) for t in
                           (None,self.w[keep].astype(float),np.maximum(0,self.ext[keep]-1))])
        assert self.mix[0,:,:,1::2].sum()==split[keep].sum()
        assert (self.mix[0,:,:,2:]+self.mix[2,:,:,2:]).sum()==self.ext[keep].sum()
        self.live=np.zeros((2,5,6,len(P_BINS)+1,len(OUTPUT)))
        if self.chunks:
            q,age,p=[np.concatenate([c[j] for c in self.chunks]) for j in range(3)]
            assert len(np.unique(q))==len(q)
            sf=self.y[q]==1
            lag=self.dur[q]-age
            dat=np.column_stack((np.ones(len(q)),sharp(lag,sf),sf,self.y[q]==2,p,lag<=32))
            g=np.searchsorted([16,24,32,64,96],age,side='right')
            h=np.searchsorted(P_BINS,p,side='right')
            for col,w in enumerate((np.ones(len(q)),self.w[q])):
                np.add.at(self.live[col],(self.task[q],g,h),dat*w[:,None])
        assert [c[3] for c in self.chunks]==list(range(3200,self.steps,3200))
        for j,age in enumerate(AGES):
            first=(self.birth+age+7)//8*8-self.birth
            exp=keep&(first<self.dur)
            assert self.counts[j,0,0].sum()==int(exp.sum())
            assert self.counts[j,0,0,:,1].sum()==int((exp&(self.y==1)&(self.dur<=32)).sum())
            assert np.isclose(self.counts[j,0,1].sum(),self.w[exp].sum(dtype=float),rtol=1.e-10)

    def result(self):
        return dict(borders=self.borders.tolist(),slots=self.qcount.tolist(),
                    totals=self.cutoffs.tolist(),panels=len(self.chunks))

def collapse(mat):
    # Standardize each choice to its selected task, exact age and initial-risk mix.
    # First coordinate includes negatives, second positives.
    n=mat.sum(-1)
    hit=mat[...,1]
    rates=np.divide(hit[:,0],n[:,0],out=np.zeros_like(n[:,0]),where=n[:,0]>0)
    assert (n<=n[:,0:1]+1.e-6).all()
    expected=rates[:,None]*n
    y=np.stack((n,hit,expected),-1)
    return y.reshape(3,4,2,8,5,4,3).sum(3)


def run(folder,n):
    assert n in (36,4000)
    output={}
    ref=Path(f'renewAccess{n}.json')
    access=json.loads(ref.read_bytes())
    for name in ['duration','head']:
        stem=METHODS[name]+f'S74U{n}'
        f=Path(stem+'.json')
        d=json.loads(f.read_bytes())
        assert digest(f)==access['groups'][name]['proof']
        data=[]
        rows=[]
        for rank,prior in zip(d['ranks'],access['groups'][name]['ranks'],strict=True):
            ob=Probe()
            info=worker(folder/'target20'/'search'/stem,rank,'tree',n,ob)
            assert info==prior
            rows.append(dict(seed=rank['seed'],**ob.result()))
            data.append((ob.counts,ob.cover,ob.mix,ob.live))
            del ob
        assert rows[0]['borders']==rows[1]['borders']
        counts,cover,mix,live=[np.sum(v,axis=0) for v in zip(*data,strict=True)]
        expected=np.array(access['groups'][name]['best']['n'])
        assert np.array_equal(mix[0].sum((0,2)),[expected[0].sum(),expected[1,1],expected[2].sum(),expected[1].sum()-expected[1,1]])
        assert mix[0,:,:,1::2].sum()==expected[:,0].sum()
        assert np.array_equal(cover[:,:,0,0].sum(1),np.full(4,expected[1].sum()))
        assert np.array_equal(cover[3,:,1,0].sum(),expected[1].sum()-expected[1,1:3].sum())
        output[name]=dict(train=digest(f),ranks=rows,cover=cover.tolist(),young=collapse(counts).tolist(),
                          mixed=mix.tolist(),risk=live.tolist())
    return dict(access=digest(ref),updates=n,tasks=TASKS,age_start=[*AGES,32,64,96],
                initial_quantiles=BANDS,probability_cutoffs=P_BINS,ranking=TECH,
                weights=['count','birth'],mixed_extra='duplicates',mix_categories=FORK,
                outcomes=['success','safety_by32','timeout','later_safety'],
                available=['all_safety','remaining_1','remaining_6','remaining_16'],
                young=['n','safety_by32','expected_by_task_age_band'],panel_fields=OUTPUT,groups=output)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))
