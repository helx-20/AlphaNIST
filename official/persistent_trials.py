"""Disjoint accounting for F001-F396 with a successful witness and two matched repeats."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import torch
from repeat_trials import compute,unpack,original,collect,value
from case_original import read_record,SEEDS,verify
from force_start_pose import TAGS
import road_cases

HERE=Path(__file__).resolve().parent
PINS={'repeat_trials.py':'5f1fa2d82cf89ef9dfe50000c3f633b90b60a1d2686e6572bb1d5716a113ed4e',
      'repeat120formal.json':'efbc80a85561c7429d1dd82be9f231c381eb0f6b00be3383d6e8326469561c2f',
      'roadCases104.json':'d01a0febf305d49fb2287cdf8570be70302f233fc0c17e9c9ed5e97b3ab31246'}
CODES=('ok','force_first','outside','speed','timeout','force_later')


def count(m,sid):
    assert m.ndim==1 and m.dtype==bool and sid.shape==m.shape
    return dict(n=int(m.sum()),slots=int(np.unique(sid[m]).size))


def same_slot(ids,success):
    assert ids.ndim==1 and ids.dtype.kind in 'iu'
    assert success.shape==ids.shape and success.dtype==bool
    return np.bincount(ids[success],minlength=int(ids.max())+1)[ids].astype(int)


def group(m,sid,code,step,witness,tasks,tags,later):
    y=code[m]
    n=step[m]
    t=tasks[m]
    assert y.shape==n.shape==(int(m.sum()),3) and (y>0).all()
    by_task=np.bincount(t,minlength=5)
    by_code=np.stack([np.bincount(f,minlength=6) for f in y.T])
    by_tag=np.bincount(tags[m],minlength=7)
    by_witness=np.bincount(witness[m],minlength=5)
    both=np.all(y==y[:,:1],axis=1)
    timing=np.max(n,1)-np.min(n,1)
    ends=np.digitize(n,[1,8,32,100],right=True)
    same=(ends==ends[:,:1]).all(1)
    pieces=np.bincount(ends[:,0],minlength=5)
    changed=(later[m]==0)
    sel=same_slot(sid,code[:,0]==0)>0
    more=same_slot(sid,(code[:,1:]==0).any(1))>0
    old_more=np.bincount((sel[m]*2+more[m]),minlength=4)
    counts=np.bincount(changed[:,0]*4+changed[:,1]*2+changed[:,2],minlength=8)
    assert m.sum()==sum(by_tag)==sum(by_task)==sum(by_witness)==sum(old_more)==sum(counts)==sum(pieces)
    return value(dict(**count(m,sid),task=by_task,tag=by_tag,classification=by_code,witness=by_witness,
        exact=both.sum(),exact_step=(both&(timing==0)).sum(),within8=(both&(timing<=8)).sum(),
        phase=pieces,matched_period=(both&same).sum(),other=old_more,next=counts,
        again=changed.sum(0),next_slots=same_slot(sid,later[:,2]==0)[m].astype(bool).sum()))


def cluster(rows):
    assert len({z['id'] for z in rows})==len(rows)
    out=[]
    for idx in sorted({z['initial'] for z in rows}):
        x=[r for r in rows if r['initial']==idx]
        v=x[0]
        assert len(x)<=v['other']+1
        for r in x:
            assert all(r[k]==v[k] for k in ('t','w','tag','other','passed'))
            assert len(r['passed'])==len(r['next'])==len(r['next_other'])==3
            assert all(0<=q<=r['other'] for q in r['passed']+r['next_other'])
            assert (r['w']==0)==bool(r['passed'][0])
            assert all(0<=q<=4 for q in r['next'])
            assert all(0<q<=5 for q in r['code'])
            assert all(1<=q<=375 for q in r['n'])
            assert all((q!=4 or s==375) and (q not in (1,5) or (s==1)==(q==1))
                       for q,s in zip(r['code'],r['n'],strict=True))
        latest=np.array([np.asarray(r['next_other'])+(np.array(r['next'])==0) for r in x])
        assert (latest==latest[:1]).all()
        n=v['other']+1
        assert max(v['passed'])+len(x)<=n
        out.append(dict(initial=int(idx),t=v['t'],tag=v['tag'],w=v['w'],tested=len(x),total=n,ids=[z['id'] for z in x],
                        passed=v['passed'],newer=latest[0].tolist()))
    return out


def newer(root,z,next_age):
    ref=HERE/f'roadCases{next_age}.json'
    panel=HERE/f'roadScaleCheck{next_age}.json'
    old=json.loads(ref.read_bytes())
    assert old==value(road_cases.run(root,next_age))
    raw=json.loads(panel.read_bytes())
    assert old['files'][panel.name]==hashlib.sha256(panel.read_bytes()).hexdigest()
    verify(raw)
    cols=[]
    source=[]
    for i,r in enumerate(raw['records']):
        assert r['seed']==SEEDS[i]
        arms=[]
        for j,name in enumerate(raw['order'][1:]):
            assert name=='v117'+road_cases.ARMS[j]+str(next_age)
            _,_,n,a,h=read_record(root,r,name,z['slot'][i],z['tag'][i],1,z['p'][i])
            source.append(h)
            arms.append(a)
        cols.append(np.stack(arms,-1))
    assert old['source']==source
    return np.stack(cols).reshape(102400,3),hashlib.sha256(ref.read_bytes()).hexdigest()


def run(root,lab,age):
    assert age in (104,108,112,116)
    for k,h in PINS.items():
        assert hashlib.sha256((HERE/k).read_bytes()).hexdigest()==h
    a,proof=unpack(root,lab,'formal','a','0')
    assert compute(a,proof,root)==json.loads((HERE/'repeat120formal.json').read_bytes())
    z,prior=collect(root)
    vals=original(z)
    later,h=newer(root,z,age)
    sid=a['sid']
    n=len(sid)
    assert n==102400
    tags=z['tag'].ravel()
    t=a['task']
    assert np.array_equal(z['slotid'].ravel(),sid)
    code=np.column_stack([np.where((a['old']==1)&~a['selected'],5,a['old']),a['out'][:,[0,2]]]).astype(int)
    step=np.column_stack([z['n'][...,6].ravel(),a['step'][:,[0,2]]])
    assert np.array_equal(code==1,(step==1)&np.isin(code,[1,5]))
    w=np.full(n,-1,int)
    number=np.zeros(n,int)
    anon=np.zeros(n,int)
    for idx,r in vals.items():
        j=np.ravel_multi_index(idx,(5,8,2560))
        assert code[j,0]>0 and step[j,0]==r['length']
        w[j]=r['witness']
        anon[j]=r['anon']
        number[j]=r['number']
    tri=(code>0).all(1)
    chosen=tri&(w>=0)&(w<4)
    assert np.array_equal(np.sort(number[w>=0]),np.arange(1,397))
    freq=(code>0).sum(1)
    assert (tri.sum(),chosen.sum(),(w==4).sum())==(103,66,37)
    assert tri[w==4].all()
    flags=(code[:,0]>0)*4+(code[:,1]>0)*2+(code[:,2]>0)
    assert np.array_equal((code>0).sum(0),[396,405,421])
    pack={}
    for k,mask in dict(all=tri,unseen=tri&(w==4),witness=chosen,
                       **{f't{j}':chosen&(t==j) for j in range(5)}).items():
        pack[k]=group(mask,sid,code,step,w,t,tags,later)
    for k in ('classification','witness','task','phase','tag','next','again','other'):
        assert np.array_equal(np.array(pack['all'][k]),np.array(pack['witness'][k])+pack['unseen'][k])
    table=[]
    for j in np.where(chosen)[0]:
        same=(sid==sid[j])
        same[j]=False
        table.append(value(dict(id=int(number[j]),initial=anon[j],t=t[j],tag=tags[j],w=w[j],code=code[j],n=step[j],
                        other=int(same.sum()),passed=(code[same]==0).sum(0),next=later[j],next_other=(later[same]==0).sum(0))))
    assert len(table)==66 and len(set(r['id'] for r in table))==66
    note=cluster(table)
    assert len(note)==pack['witness']['slots']
    assert sum(r['tested'] for r in note)==len(table)
    assert sum(r['tested'] for r in note if r['passed'][0])==pack['witness']['witness'][0]
    assert sum(r['tested'] for r in note if r['newer'][2])==pack['witness']['next_slots']
    return value(dict(clusters=note,pin=PINS,proof=proof['source'],age=age,reference=h,records=prior,groups=pack,rows=table,
        order=CODES,start=TAGS,counts=np.bincount(freq,minlength=4),flags=np.bincount(flags,minlength=8),
        groups_with_later=np.bincount(flags[later[:,2]>0],minlength=8)))


if __name__=='__main__':
    torch.set_num_threads(2)
    out=run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
    with Path(sys.argv[4]).open('x') as f:
        json.dump(out,f,separators=(',',':'),sort_keys=True,allow_nan=False)
        f.write('\n')
    print(out['counts'],out['flags'],out['groups_with_later'])
    print(out['groups']['witness'])
