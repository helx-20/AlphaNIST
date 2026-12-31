"""Evaluate an already defined motion marker on the other starts represented by timeouts."""
from pathlib import Path
import hashlib,json,sys
import torch
import numpy as np
from lift_motion import COHORT,BASE,LIMITS,TARGET,DUR,IDS,collect,original,SEEDS,batches,extract,tracks,run_motion,value,classify


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def onset(g,r,h,L=25,k=5,D=20):
    assert g.shape==r.shape==h.shape and np.isfinite([g,r,h]).all()
    a=0
    for t,x in enumerate(g):
        if x>L:a=t+1
        if t-a+1<k:continue
        if ((r[t]-r[a:t-k+2]>=D)&(h[t]-h[a:t-k+2]>=D)).any():
            return t+1


def run(root):
    assert sha(BASE/'timeout120.json')==COHORT
    assert sha(BASE/'lift120.json')=='c7f3cb20af42597af68121dba95320635ea5977a0869bc9e9c7b15d09cf03b92'
    baseline=json.loads((BASE/'lift120.json').read_bytes())
    assert sha(BASE/'lift_motion.py')==baseline['source']['pipeline']
    assert LIMITS[-1]==25 and TARGET==20 and DUR==5
    audit=json.loads((BASE/'timeout120.json').read_bytes())
    z,receipt=collect(root)
    assert value(receipt)==audit['source']['official']
    index=original(z)
    which={int(z['slotid'][j]):v['anon'] for j,v in index.items() if v['anon'] in IDS}
    assert len(which)==6 and len(set(which.values()))==6
    path=root/'case120ease/formala.pt'
    assert sha(path)==audit['source']['repeated']
    tape=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    cols={(v['block'],v['seed']-v['block'],v['m']):v for v in tape['rows']}
    assert len(cols)==120
    old=z['a'][:,:,:,6]==4
    selected=z['slotid']
    prior=set(map(int,selected[old]))
    assert len(prior)==35 and set(which)<=prior
    labels=np.full((*old.shape,3),-1,np.int8)
    def records():
        for j,s in enumerate(SEEDS):
            for i,(_,v,cert) in enumerate(batches(root,s,'policy')):
                assert value(cert)==audit['source']['supplement'][8*j+i]
                yield j,i,[v,cols[s,i,0],cols[s,i,4]]
    for j,i,obs in records():
        labels[j,i,:,0]=obs[0]['code']
        for k,u in enumerate(obs[1:],1):
            np.testing.assert_array_equal(z['slot'][j,i],u['slots'].numpy())
            labels[j,i,:,k]=classify(u['y'].numpy()[:,1:],u['length'].numpy())
    assert (labels>=0).all()
    for k,h in enumerate(audit['counts']):
        m=np.zeros((5,5),np.int64)
        np.add.at(m,(z['a'][:,:,:,6].ravel(),labels[...,k].ravel()),1)
        assert m.tolist()==h
    keys=prior|set(map(int,selected[(labels==4).any(-1)]))
    serial={v:i+1 for i,v in enumerate(sorted(keys))}
    rows,initial=[],{}
    n=0
    for j,i,obs in records():
        for t in np.flatnonzero(np.isin(selected[j,i],list(keys))):
            s=int(selected[j,i,t])
            if s not in initial:initial[s]=obs[0]['start'][t]
            p=initial[s]
            pair=[]
            for a,src in enumerate(obs):
                ini,frames=extract(src,t,'ease' if a else 'policy')
                np.testing.assert_allclose(p[:3],ini[:3],rtol=0,atol=6.e-5)
                np.testing.assert_allclose(p[6:],ini[6:],rtol=0,atol=6.e-5)
                q,g,r,h=tracks(frames)
                a1=onset(g,r[:,2],h[:,2])
                m=run_motion(frames,ini)
                assert (a1 is not None)==(m['rise'][-1]['mm']>=20)
                code=int(labels[j,i,t,a])
                assert (code!=4 or len(g)==375) and (code!=0 or q.min()<1)
                if s in which:
                    x=baseline['rows'][n]
                    assert x['initial']==which[s] and x['runs'][a]==value(dict(code=code,**m))
                pair.append(dict(code=code,n=len(g),at=a1,mm=m['rise'][-1]['mm'],
                                 z20=m['drop20'],start=g[0],end=g[-1],late=m['min_tail'],best=q.min()))
            n+=int(s in which)
            rows.append(dict(arm='seed' if s in which else 'old' if s in prior else 'new',
                             id=serial[s],task=t//512,tag=z['tag'][j,i,t],
                             trial=len(rows)+1,timeout=bool(old[j,i,t]),runs=pair))
    assert len(initial)==len(keys) and n==len(baseline['rows'])==27
    assert np.isin(selected,list(keys)).sum()==len(rows)
    return value(dict(source=dict(pipeline=sha(Path(__file__)),selected=sha(BASE/'lift120.json'),
                                  full=COHORT),definition=[25,5,20],rows=rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    d=run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(d,f,sort_keys=True,allow_nan=False,separators=(',',':'))
        f.write('\n')
    for group in ('seed','old','new'):
        v=[x for x in d['rows']if x['arm']==group]
        print(group,len(set(q['id']for q in v)),len(v),sum(x['timeout']for x in v))
        for code in (0,4):
            a=[r for x in v for r in x['runs'] if r['code']==code]
            print(code,len(a),sum(y['at']is not None for y in a))
