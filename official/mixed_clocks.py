"""Replay independent single-admission clocks on the original paths of a mixed-age training run."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from renew_access import worker
from renew_traffic import digest,METHODS,TASKS,W,load
from renew_binary import lookup

PLANS=('head','windows','even','tilt')
ARCS=((32,39),(64,71),(96,103),(121,128))
# zero means currently outside the four target bands
BAND=np.zeros(351,np.int8)
for j,(a,b) in enumerate(ARCS,1):
    BAND[a:b+1]=j
WORDS={'even':'12341234','tilt':'12131214'}
FIELDS=['selected','source_steps','safety','timeout','fail_ge6','fail_1','weight','weighted_safety','weighted_timeout']
SHIFT=['same','earlier','later','left','right']


def quota(rule,k,t,rank):
    assert rule in WORDS and 0<=k<=20 and t>0 and t%8==0 and rank in (0,1)
    off=(t//32+4*rank)%8
    s=(WORDS[rule]*4)[off:off+k]
    n=[s.count(str(j)) for j in range(1,5)]
    assert sum(n)==k
    return n


def choose(rule,groups,k,t,rank):
    """Groups in descending merit, stable on ties. Return positions, requests and unused seats."""
    assert np.all((groups>=0)&(groups<=4))
    all_ids=np.arange(len(groups))
    if rule=='head':
        return all_ids[:k],None
    if rule=='windows':
        return np.flatnonzero(groups)[:k],None
    req=quota(rule,k,t,rank)
    sel=[np.flatnonzero(groups==j)[:n] for j,n in enumerate(req,1)]
    return np.sort(np.concatenate(sel)),req


def movement(left,right,keep):
    both=(left!=0)&(right!=0)
    valid=keep&((left!=0)|(right!=0))
    out=np.select([both&(left==right),both&(left<right),both&(left>right),left!=0],np.arange(4),4)
    n=np.bincount(out[valid],minlength=5)
    assert sum(n[:4])==np.count_nonzero(keep&(left>0))
    assert sum(n[:3])+n[4]==np.count_nonzero(keep&(right>0))
    return n.tolist()


def table(age,keep,labels,durations,weights):
    i=np.flatnonzero(keep&(age>0))
    left=durations[i]-age[i]
    fail=labels[i]>0
    w=weights[i].astype(np.float64)
    assert (left>=1).all() and (left<=350).all()
    def record(v):
        return [int(v.sum()),int(left[v].sum()),int((labels[i][v]==1).sum()),int((labels[i][v]==2).sum()),
                int((fail[v]&(left[v]>=6)).sum()),int((fail[v]&(left[v]==1)).sum()),
                float(w[v].sum()),float(w[v&(labels[i]==1)].sum()),float(w[v&(labels[i]==2)].sum())]
    return record(np.ones(len(i),bool)),np.bincount(age[i],minlength=129).tolist(),i,record


class Replay:
    def __init__(self,rank,at):
        self.rank=rank
        self.at=at

    def law(self,q):
        assert q.shape==(262144,)

    def start(self,keep,birth,label,task,slot,dur,w,tape,steps):
        self.keep=keep
        self.birth=birth
        self.label=label
        self.kind=task[slot]
        self.dur=dur
        self.w=w
        self.steps=steps
        self.age={p:np.zeros(len(birth),np.uint8) for p in PLANS}
        self.all=np.ones(len(birth),bool)
        moves=tape['moves'].numpy().astype(np.int64)
        assert np.array_equal(self.at//W,birth)
        self.all[lookup(self.at,moves[:,0]*W+moves[:,2])]=False
        del self.at
        assert self.all.sum()==len(birth)-len(moves)
        self.exposed=self.all&(birth+128<steps)
        assert np.array_equal(keep,self.all&(birth<=steps-350))
        self.record=np.zeros((len(PLANS),5,5),np.int64)
        self.checks=0
        self.room=np.zeros(21,np.int64)

    def add(self,t,q,b,stop,ids,z,k,chosen,fresh):
        self.checks+=1
        assert t==8*self.checks and k==min(20,fresh//2,len(ids))
        capacity=min(20,fresh//2)
        self.room[capacity]+=1
        live=np.flatnonzero((b>=32)&(b<=128)&(stop[q]>0))
        assert self.all[q[live]].all()
        ordered=live[np.argsort(-z[live],kind='stable')]
        idx=q[ordered]
        for j,p in enumerate(PLANS):
            age=self.age[p]
            avail=ordered[age[idx]==0]
            if p=='head':
                np.testing.assert_array_equal(np.sort(avail),ids)
            g=BAND[b[avail]]
            pos,request=choose(p,g,capacity,t,self.rank)
            src=avail[pos]
            roots=q[src]
            if p=='head':
                assert np.array_equal(roots,chosen)
            assert not age[roots].any()
            age[roots]=b[src]
            hist=self.record[j]
            hist[0]+=np.bincount(g,minlength=5)
            hist[1]+=np.bincount(g[self.exposed[q[avail]]],minlength=5)
            hist[2]+=np.bincount(g[pos],minlength=5)
            hist[3]+=np.bincount(g[pos][self.exposed[roots]],minlength=5)
            if request is not None:
                hist[4,1:]+=request

    def finish(self,split):
        assert self.checks==(self.steps-1)//8
        assert np.array_equal(self.age['head']>0,split)
        runs={}
        for j,p in enumerate(PLANS):
            age=self.age[p]
            r=self.record[j]
            assert not np.any(age[~self.all])
            assert (r[1,1:]<=self.exposed.sum()).all()
            assert (r[:2]>=r[2:4]).all()
            assert r[2].sum()==np.count_nonzero(age)
            assert r[3].sum()==np.count_nonzero(age[self.exposed])
            if p in WORDS:
                assert r[4].sum()==np.dot(np.arange(21),self.room)
                assert (r[2]<=r[4]).all()
            counts,hist,i,record=table(age,self.keep,self.label,self.dur,self.w)
            by_window=[record(BAND[age[i]]==b) for b in range(5)]
            by_phase=[record((age[i]+self.birth[i])%32==u) for u in range(0,32,8)]
            by_task=[record(self.kind[i]==t) for t in range(5)]
            for part in (by_window,by_phase,by_task):
                np.testing.assert_allclose(np.sum(part,0),counts)
            if p!='head':
                assert not r[2,0] and not by_window[0][0]
            runs[p]=dict(access=r.tolist(),complete=counts,ages=hist,by_window=by_window,
                         by_phase=by_phase,by_task=by_task)
        changes={}
        for j,left in enumerate(PLANS):
            for right in PLANS[:j]:
                changes[left+'_'+right]=movement(self.age[left],self.age[right],self.keep)
        self.data=dict(usable=int(self.all.sum()),exposed=int(self.exposed.sum()),complete=int(self.keep.sum()),
                       capacity=self.room.tolist(),safety=int((self.label[self.keep]==1).sum()),
                       timeout=int((self.label[self.keep]==2).sum()),arms=runs,changes=changes)


def evaluate(root,n):
    assert n in (36,4000)
    name=METHODS['head']+'S74U'+str(n)
    f=Path(name+'.json')
    ref=json.loads(f.read_bytes())
    assert ref['rule']=='head' and ref['limit']==20 and ref['stem']==name
    assert ref['solver_faults']==0 and ref['updates']==ref['entropy_on']==n and ref['arm']=='tree'
    folder=root/'target20'/'search'/name
    rows=[]
    for i,r in enumerate(ref['ranks']):
        assert r['seed']==74+i
        path=folder/f"tree-{r['seed']}.pt"
        assert digest(path)==r['record']
        at=load(path)['draw_summary']['resets'][:,0].long().numpy().copy()
        obs=Replay(i,at)
        p=worker(folder,r,'tree',n,obs)
        x=obs.data
        assert x['complete']==p['used']
        assert x['arms']['head']['complete'][0]==sum(row[2] for row in p['slots'])
        assert x['arms']['head']['complete'][2:4]==[row[2] for row in p['slots'][1:]]
        rows.append(x)
    assert len(rows)==2
    return dict(source=digest(f),updates=n,windows=ARCS,words=WORDS,plans=PLANS,fields=FIELDS,
                columns=['available','eligible_128','selected','selected_128','requested'],groups=SHIFT,
                ranks=rows,tasks=TASKS)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(evaluate(Path(sys.argv[1]),int(sys.argv[2])),indent=1,allow_nan=False))
