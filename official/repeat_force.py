"""Recheck the force threshold and order of changes in closed-loop replications, without changing scoring."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from repeat_path import read_pair,firstbins,group,LANES,COLS,AUX,SEEDS,value
from tape_check import seq,earliest
from pose_check import metrics,safety

HOME=Path(__file__).resolve().parent
PINS={'repeat_path.py':'097e159b87a1303905f05fd1a54f87ab34cadb2565d21ad17147a705a1e144d2',
      'diverge120formal.json':'437f2941b52a54873c3cc9af3e0cdd86b8419d71890d656ac6f08bef759e4d76',
      'ease120formal.json':'ec264e1e9e57cd67836fc7744ab6ed16837d3ace0b816b7397926fa791d39dc3'}


def pack(x):
    n=x['length'].numpy().astype(int)
    p=x['path'].numpy()
    g=x['aux'].numpy()
    last=n.cumsum()-1
    y=x['y'].numpy()
    # Force is checked on every frame, including simultaneous flags.
    assert np.array_equal(p[last,7]>50,y[:,2])
    assert (p[:,7]>=0).all() and (p[:,7]>50).sum()==y[:,2].sum()
    flags=np.column_stack([(np.abs(g[:,:7])>1).any(1),safety(p,metrics(p))])
    np.testing.assert_array_equal(flags[last],y[:,1:5])
    assert flags.any(1).sum()==flags[last].any(1).sum()
    return n,p,g,y


def one(bad,good,trigger):
    p,g,n,b=bad
    q,h,m,c=good
    # Rows include both endpoints. The losing arm may outlive the successful one.
    assert n==len(p)==len(g) and m==len(q)==len(h) and c[4] and not c[1:4].any()
    assert trigger in [1,2,3,4,5] and (trigger in (1,5))==bool(b[2])
    peak=float(p[:,7].max())
    safe=float(q[:,7].max())
    assert bool(peak>50)==bool(b[2]) and safe<=50
    i=min(n,m)
    l=p[:i]
    r=q[:i]
    def first(v):
        hit=np.flatnonzero(v)
        return int(hit[0]+1) if hit.size else 0
    cmd=first((g[:i,7:]!=h[:i,7:]).any(1))
    arm=first((g[:i,:7]!=h[:i,:7]).any(1))
    point=first((l[:,:3]!=r[:,:3]).any(1))
    obj=first((l[:,12:15]!=r[:,12:15]).any(1))
    hand=first((l[:,18:]!=r[:,18:]).any(1))
    grip=first(l[:,11]!=r[:,11])
    force=first(l[:,7]!=r[:,7])
    touch=first((l[:,7]>5)|(r[:,7]>5))
    high=first((l[:,7]>0)|(r[:,7]>0))
    jump=first(np.linalg.norm(l[:,:3].astype(float)-r[:,:3],axis=1)>.00001)
    signal=first((l!=r).any(1)|(g[:i,:7]!=h[:i,:7]).any(1))
    overlap=bool(n<=m)
    # The series is never padded after successful termination.
    return dict(peak=peak,safe=safe,loss=n,win=m,same=int(n==m),ok_flag=bool(b[4]),
                force_first=first(p[:,7]>5),force_other=first(q[:,7]>5),
                prior=float(p[:-1,7].max(initial=0)),paired=float(q[n-1,7]) if overlap else None,
                lead=bool(n<m),same_window=overlap,cmd=cmd,arm=arm,point=point,obj=obj,hand=hand,grip=grip,
                force=force,touch=touch,high=high,jump=jump,signal=signal,code=int(trigger))


def detail(a,b):
    z=read_pair(a,b)
    raw=[pack(a),pack(b)]
    ends=[v[0].cumsum() for v in raw]
    def take(j,i):
        n,p,g,y=raw[j]
        seg=slice(ends[j][i]-n[i],ends[j][i])
        return p[seg],g[seg],int(n[i]),y[i]
    out=[]
    for i in np.flatnonzero(z['flip']):
        j=int(z['u'][i]==0)
        t=one(take(j,i),take(1-j,i),z['lose'][i])
        assert t['cmd']==z['command'][i] and t['touch']==z['at'][i]
        assert t['jump']==z['position'][i] and t['signal']==z['sensor'][i]
        assert t['signal'] and (not t['cmd'] or t['signal']<t['cmd'])
        out.append(dict(**t,task=int(z['task'][i]),side=j))
    return out,group(z['u'],z['v'])


def order(d,h):
    # Earlier, simultaneous, later, absent either event in the shared window.
    return 3 if not d or not h else int(1+(d>h)-(d<h))


def summary(rows):
    n=len(rows)
    t=lambda k:np.array([u[k] for u in rows],dtype=float)
    stat=dict(n=n,loss_time=firstbins(t('loss')),win_time=firstbins(t('win')),
              loss_first=t('lead').sum(),same=t('same').sum(),win_first=n-t('same_window').sum(),
              flag=t('ok_flag').sum(),first=t('side').sum(),before=t('signal').max(initial=0))
    stats={}
    for k in ('signal','arm','point','obj','hand','grip','force','cmd','jump'):
        a=t(k)
        data=dict(seen=int((a>0).sum()),first8=int(((a>0)&(a<=8)).sum()),bins=firstbins(a))
        for c in ('touch','high','cmd'):
            b=t(c)
            vals=np.array([order(u[k],u[c]) for u in rows],dtype=int)
            x=np.bincount(vals,minlength=4)
            assert x.sum()==n and x[3]==((a==0)|(b==0)).sum()
            data[c]=x
            data[c+'_later_or_absent']=int(((a>0)&((a<b)|(b==0))).sum())
        stats[k]=data
    return dict(**stat,timing=stats)


def band(rows):
    assert all(r['peak']>50 and r['safe']<=50 for r in rows)
    force=np.array([r['peak'] for r in rows])
    control=np.array([r['safe'] for r in rows])
    assert np.isfinite(force).all() and np.isfinite(control).all()
    def split(x,cut):
        return np.searchsorted(cut,x,side='left')
    def bins(x,cut):
        return np.bincount(split(x,cut),minlength=len(cut)+1)
    # All upper endpoints are included. The historic termination rule is >50.
    x=split(force,[55,70,100])
    y=split(control,[5,25,45])
    grid=np.bincount(x*4+y,minlength=16).reshape(4,4)
    assert grid.sum()==len(rows)
    valid=[r for r in rows if r['paired'] is not None]
    assert all(r['loss']<=r['win'] for r in valid)
    delta=np.array([r['peak']-r['paired'] for r in valid])
    assert np.all(delta>0)
    return dict(n=len(rows),grid=grid,missing=len(rows)-len(valid),common=len(valid),
                same_time=bins(np.array([r['paired'] for r in valid]),[5,25,45]),
                delta=bins(delta,[5,20,50]),gap=bins(force-control,[5,20,50]),
                trigger_step=sum(r['force_first']==r['loss'] for r in rows),
                flag=sum(r['ok_flag'] for r in rows),
                safe_before=sum(r['win']<r['loss'] for r in rows),
                first_take=sum(r['side']==0 for r in rows),
                no_change=sum(not r['cmd'] for r in rows))


def compare(rows):
    cut=[r for r in rows if r['code'] in (1,5)]
    sub=dict(all=rows,force=cut,first=[r for r in cut if r['code']==1],
             later=[r for r in cut if r['code']==5],other=[r for r in rows if r['code'] not in (1,5)])
    sub.update({'task'+str(i):[r for r in cut if r['task']==i] for i in range(5)})
    sub.update({'side'+str(i):[r for r in cut if r['side']==i] for i in range(2)})
    timing={k:summary(v) for k,v in sub.items()}
    bands={k:band(v) for k,v in sub.items() if k not in ('all','other')}
    for keys in [['first','later'],['side0','side1'],['task'+str(i) for i in range(5)]]:
        for k,v in bands['force'].items():
            np.testing.assert_equal(sum(bands[q][k] for q in keys),v)
    return dict(timing=timing,bands=bands)


def run(root):
    for f,h in PINS.items():
        assert hashlib.sha256((HOME/f).read_bytes()).hexdigest()==h
    ref=json.loads((HOME/'diverge120formal.json').read_bytes())
    digest=ref['proof']
    assert digest==json.loads((HOME/'ease120formal.json').read_bytes())['proof']
    file=root/'case120ease'/'formala.pt'
    with file.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==digest['source']
    raw=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
    assert raw['cols']==list(COLS) and raw['aux']==list(AUX)
    assert digest['batches']==40 and len(raw['rows'])==120
    rows=[]
    cross=np.zeros((6,6),dtype=int)
    for j in range(40):
        batch={k['m']:k for k in raw['rows'][3*j:3*j+3]}
        a,b=batch[0],batch[4]
        assert a['noise']==digest['keys'][j]['noise'] and a['block']==SEEDS[j//8]
        assert a['seed']==a['block']+j%8
        part,table=detail(a,b)
        rows+=part
        cross+=table
    np.testing.assert_equal(cross,ref['rows']['all']['cross'])
    result=compare(rows)
    assert len(rows)==ref['rows']['flip']['n']==456
    np.testing.assert_equal(result['timing']['all']['timing']['signal']['bins'],ref['rows']['flip']['bins']['sensor'])
    assert result['bands']['force']['n']==388
    assert result['bands']['force']['trigger_step']==sum(r['prior']<=5 for r in rows if r['code'] in (1,5))
    return value(dict(pins=PINS,source=digest['source'],cross=cross,**result))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
