"""Read two closed-loop natural-action repetitions with common draws through their shorter endpoint."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import torch
from case_card import value
from case_original import classify
from tape_check import seq,earliest
from ease_replay import LANES,SEEDS,BLOCK,COLS,AUX
from repeat_trials import group

SRC=Path(__file__).resolve().parent


def read_pair(a,b):
    for k in ['raw','bound','scale','q','limit','slots','friction']:
        assert torch.equal(a[k],b[k])
    for k in ['noise','draw','block','seed','bank']:
        assert a[k]==b[k]
    x,y=a['length'].numpy(),b['length'].numpy()
    assert x.shape==y.shape==(LANES,)
    n=np.minimum(x,y)
    assert n.min()>=1 and n.max()<=375
    start=n.cumsum()-n
    ia,ib=seq(x.cumsum()-x,n),seq(y.cumsum()-y,n)
    load=lambda k:(a[k].numpy()[ia],b[k].numpy()[ib])
    assert np.array_equal(*load('eps'))
    def outcome(v):
        f=classify(v['y'].numpy()[:,1:],v['length'].numpy()).astype(int)
        return np.where((f==1)&(v['length'].numpy()>1),5,f)
    u,v=outcome(a),outcome(b)
    flip=(u==0)^(v==0)
    g,h=load('aux')
    p,q=load('path')
    m,l=load('mu')
    assert g.shape==(n.sum(),15) and h.shape==g.shape
    assert p.shape==(n.sum(),21) and q.shape==p.shape
    assert np.array_equal(g[start,7:],h[start,7:])
    pos=np.linalg.norm(p[:,:3].astype(float)-q[:,:3],axis=1)*1000
    arm=np.linalg.norm(p[:,18:21].astype(float)-q[:,18:21],axis=1)*1000
    force=np.abs(p[:,7].astype(float)-q[:,7])
    dur=np.maximum(p[:,7],q[:,7])
    init=np.abs(a['start'].numpy().astype(float)-b['start'].numpy())
    pose=init[:,[0,1,2,*range(6,13)]].max(1)*1000
    mover=earliest((g[:,7:]!=h[:,7:]).any(1),n)
    sensed=earliest((g[:,:7]!=h[:,:7]).any(1)|(p!=q).any(1),n)
    assert not np.any(flip&(sensed==0))
    f=earliest(force>5,n)
    i=earliest(pos>.01,n)
    j=earliest(arm>.01,n)
    at=earliest(dur>5,n)
    pre=np.arange(len(force))-np.repeat(start,n)+1
    fixed=(pre<np.repeat(mover,n))|np.repeat(mover==0,n)
    where=lambda w:np.maximum.reduceat(np.where(fixed,w,0.),start)
    dx=where(pos)
    da=where(arm)
    df=where(force)
    d=earliest(((g[:,7:14]-h[:,7:14])!=0).any(1),n)
    assert not ((mover==1)|(d==1)).any()
    assert np.array_equal((f>0)&((mover==0)|(f<mover)),df>5)
    assert np.array_equal((i>0)&((mover==0)|(i<mover)),dx>.01)
    assert np.array_equal((j>0)&((mover==0)|(j<mover)),da>.01)
    return dict(u=u,v=v,n=n,flip=flip,time=(x!=y),sensor=sensed,command=mover,
                mean=earliest((m!=l).any(1),n),joint=d,hand=j,position=i,force=f,
                at=at,dx=dx,df=df,da=da,pose=pose,angle=init[:,3:6].max(1),
                lose=np.where(v==0,u,v),height=np.maximum.reduceat(dur,start),
                same_obs=np.full(LANES,a['initial']==b['initial']),order=np.full(LANES,(a['draw']%2)),task=np.arange(LANES)//BLOCK)


def firstbins(c):
    return np.bincount(np.digitize(c,[1,2,9,33,129]),minlength=6)


def panel(z,mask):
    r={k:a[mask] for k,a in z.items()}
    d,m,q=r['sensor'],r['command'],r['mean']
    before=(d!=0)&((m==0)|(d<m))
    assert not np.any((m==0)&(d==0)&r['flip'])
    out=dict(n=len(m),flip=r['flip'].sum(),cross=group(r['u'],r['v']),
             bins={k:firstbins(r[k]) for k in ['n','command','sensor','mean','position','hand','force','at']},
             command_first=((m>0)&((d==0)|(m<=d))).sum(),state_first=before.sum(),
             no_change=((m==0)&(d==0)).sum(),state_before_mean=(before&((q==0)|(d<q))).sum(),
             same_until=(m==0).sum(),same_joint=(r['joint']==0).sum(),
             init_diff=(r['pose']>0).sum(),angle_diff=(r['angle']>0).sum(),
             start_max_mm=r['pose'].max(initial=0),angle_max=r['angle'].max(initial=0),
             init_observations=r['same_obs'].sum(),same_until_and_force=((m==0)&(r['df']>5)).sum(),
             first_force=((r['u']==1)|(r['v']==1)).sum(),prior_pos=(r['dx']>.01).sum(),
             prior_hand=(r['da']>.01).sum(),prior_force=(r['df']>5).sum(),
             prior_any=((r['df']>5)|(r['dx']>.01)|(r['da']>.01)).sum(),
             prior_large=((r['df']>50)|(r['dx']>1)|(r['da']>1)).sum(),
             any_pos=(r['position']>0).sum(),any_hand=(r['hand']>0).sum(),any_force=(r['force']>0).sum(),
             max_prior_mm=r['dx'].max(initial=0),max_prior_f=r['df'].max(initial=0),
             any_window=(r['at']>0).sum(),time=r['time'].sum())
    assert sum(out[k] for k in ['command_first','state_first','no_change'])==out['n']
    for k,t in out['bins'].items():
        assert t.sum()==len(m)
    return out


def compute(root,src,phase):
    d=json.loads((src/('ease120'+phase+'.json')).read_bytes())
    proof=d['proof']
    assert proof['phase']==phase
    path=root/'case120ease'/(phase+'a.pt')
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==proof['source']
    data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert list(COLS)==data['cols'] and list(AUX)==data['aux']
    pieces=[]
    for j in range(proof['batches']):
        r={k['m']:k for k in data['rows'][3*j:3*j+3]}
        assert set(r)=={0,2,4} and r[0]['block']==SEEDS[j//8] and r[0]['seed']==r[0]['block']+j%8
        assert r[0]['noise']==proof['keys'][j]['noise']
        pieces.append(read_pair(r[0],r[4]))
    z={k:np.concatenate([w[k] for w in pieces]) for k in pieces[0]}
    masks=dict(all=np.ones(len(z['u']),bool),flip=z['flip'],both=(z['u']>0)&(z['v']>0),
               ok=(z['u']==0)&(z['v']==0))
    same=(z['pose']==0)&(z['angle']==0)&z['same_obs']
    for k,use in [('init',same),('other',~same),('adjacent',z['order']==1),('between',z['order']==0)]:
        masks[k]=use
        masks[k+'_flip']=use&z['flip']
    masks.update({f't{i}':(z['task']==i)&z['flip'] for i in range(5)})
    masks.update({f'f{i}':(z['lose']==i)&z['flip'] for i in range(1,6)})
    rows={k:panel(z,m) for k,m in masks.items()}
    np.testing.assert_equal(rows['all']['cross'],d['panels']['all']['cross']['02'])
    for keys,who in [(['flip','both','ok'],'all'),(['init','other'],'all'),
                     (['adjacent','between'],'all'),(['init_flip','other_flip'],'flip'),
                     (['adjacent_flip','between_flip'],'flip'),([f't{i}' for i in range(5)],'flip'),
                     ([f'f{i}' for i in range(1,6)],'flip')]:
        for t in ['n','command_first','state_first','no_change','same_until','cross','prior_any','prior_large']:
            np.testing.assert_equal(sum(rows[k][t] for k in keys),rows[who][t])
    return value(dict(proof=proof,rows=rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    result=compute(Path(sys.argv[1]),SRC,sys.argv[2])
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for k in ['all','flip','ok','both']:
        print(k,{q:v for q,v in result['rows'][k].items() if q not in ['cross','bins']})
