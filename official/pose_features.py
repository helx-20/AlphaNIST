"""Summarize pre-termination pose, alignment history and matched controls without exporting slots."""
import sys,json
from pathlib import Path
import numpy as np
from pose_check import inspect,digest,SEEDS,BOARDS,TASKS,XY,TILT
from path_geometry import DEPTH

Y=('success','force','outside','timeout')
ALIGN=('both_ok','xy_only_out','tilt_only_out','both_out')
TAGS=('start_random','start_assembled','start_near_assembled','start_pick','grasped_near_goal',
      'start_grasped','start_near_grasped')


def which(v):
    return int(v[0]>=XY)+2*int(v[2]>=TILT)


def describe(p,d,h,flags):
    """p has t=0..T, h has t=1..T. d is nominal depth, in metres."""
    assert len(p)==len(h)+1 and h.shape[1]==21
    unsafe,force,outside,success,expired=map(bool,flags)
    assert not unsafe and not (force and outside) and (force or outside or success or expired)
    kind=1 if force else 2 if outside else 0 if success else 3
    aligned=(p[:,0]<XY)&(p[:,2]<TILT)
    pre=p[-2]
    last=p[-1]
    assert (which(pre)==0)==aligned[-2] and (which(last)==0)==aligned[-1]
    assert bool(aligned[-1] and last[1]<.001)==success
    # t=0 belongs to the trial even for one-step terminations.
    gap=np.linalg.norm(h[:,8:11],axis=1)
    root=h[-1,12:15]
    bound=(root<np.array([0.,-.675,-.05],np.float32))|(root>np.array([1.,.675,1.],np.float32))
    assert bool(bound.any())==outside
    zfloor=bool(root[2]<np.float32(-.05))
    above=(p[:-1,1]>d)
    at_mouth=(p[:-1,1]<=d+.0025)&(p[:-1,1]>=-.0025)
    near=(p[:-1,0]<.01)&at_mouth
    step=pre[1]-last[1]
    t=len(h)
    tail=p[max(0,t-25):]
    before=p[max(0,t-5):t]
    fv=float(h[-1,7])
    assert (fv>50)==force
    prev=float(h[-2,7]) if t>=2 else None
    return dict(kind=kind,t=t,terminal_success=success,pre=which(pre),end=which(last),start=which(p[0]),
                dx=float(pre[0]*1e3),tilt=float(np.rad2deg(pre[2])),z=float(pre[1]*1e3),
                last_dx=float(last[0]*1e3),last_tilt=float(np.rad2deg(last[2])),last_z=float(last[1]*1e3),
                force=fv,prev_force=prev,step_mm=float(step*1e3),grip=float(gap[-1]*1e3),
                max_grip=float(gap.max()*1e3),change_grip=float(np.linalg.norm(h[-1,8:11]-h[0,8:11])*1e3),
                gap5=float(np.linalg.norm(h[max(0,t-6),8:11])*1e3),
                floor=zfloor,x_oob=bool(bound[0]),y_oob=bool(bound[1]),
                pre_above=bool(above[-1]),pre_near=bool(near[-1]),pre_entered=bool(not above[-1] and aligned[-2]),
                ever=bool(aligned[:-1].any()),ever_near=bool((aligned[:-1]&at_mouth).any()),
                ever_in=bool((aligned[:-1]&~above).any()),ever_in_end=bool((aligned&(p[:,1]<=d)).any()),
                ever_close=bool((aligned&(p[:,1]<.003)).any()),
                never5=bool(((before[:,0]>=XY)|(before[:,2]>=TILT)).all()),
                early_exit=bool((t<=8) and kind in (1,2)),
                timeout5=bool(aligned[-1] and last[1]>=.001 and last[1]<.005),
                aligned_tail=int(((tail[:,0]<XY)&(tail[:,2]<TILT)).sum()),
                zspan_mm=float(np.ptp(tail[:,1])*1e3),lateralspan_mm=float(np.ptp(tail[:,0])*1e3),
                drift_mm=float((tail[0,1]-tail[-1,1])*1e3),last25_grip_min=float(gap[-25:].min()*1e3),
                tail_zmin=float(tail[:,1].min()*1e3),min_xy=float(p[:,0].min()*1e3),
                yaw=float(np.rad2deg(np.abs(h[-1,6]))),t1=bool(t==1),depth_end=bool(last[1]<.001))


def compare(v,others,radius=.001):
    """Equal weight per failed trial. Compare to first nearby-height frame of each successful sibling.
    Censor the final successful frame so that the contrast never requires an aligned endpoint.
    """
    rows=[]
    for p in others:
        idx=np.flatnonzero(np.abs(p[:-1,1]-v['z']*.001)<=radius)
        if len(idx)==0:
            continue
        f=p[idx[0]]
        rows.append((which(f)==0,f[0]*1000,np.rad2deg(f[2]),abs(f[1]*1000-v['z'])))
    return np.mean(rows,0) if rows else None


def collect(root,source):
    groups={}
    matched=0
    ok_grip=[]
    stats={}
    for seed,g,proof in zip(SEEDS,BOARDS,source['records'],strict=True):
        info,batches=inspect(root,seed,g,True)
        assert info==proof
        for r,p,h,exact in batches:
            starts=np.array(r['start_xy_z_tilt'],np.float32)
            offsets=np.r_[0,np.cumsum(r['length'])]
            assert np.isfinite(starts).all()
            flags=np.array(r['outcome'],bool)
            bad=flags[:,:3].any(1)|~flags[:,3]
            # Sanity comparator for hand-object separation in completed successful trajectories.
            pos=h[:,8:11].astype(float)
            m=np.linalg.norm(pos,axis=1)*1000
            maxm=np.maximum.reduceat(m,offsets[:-1])
            ok_grip.extend(maxm[~bad&exact].tolist())
            for i in np.flatnonzero(exact):
                a,b=offsets[i:i+2]
                t=int(i//512)
                slot=r['slots'][i]
                key=(seed,t,slot)
                assert 0<=slot<8192 and 0<=t<5
                z=np.vstack((starts[i],p[a:b]))
                rec=groups.setdefault(key,dict(good=[],bad=[]))
                matched+=1
                if not bad[i]:
                    rec['good'].append(z)
                else:
                    row=describe(z,DEPTH[t],h[a:b],flags[i])
                    row.update(task=t,tag=r['tag'][i])
                    rec['bad'].append(row)
    assert matched==source['totals']['trials']-source['totals']['different']
    assert matched==102400 and len(groups)==37530
    failures=[]
    for rec in groups.values():
        for v in rec['bad']:
            succ=rec['good']
            v['others']=len(succ)+len(rec['bad'])-1
            v['sibling']=len(succ)
            for mm in [.5,1,2]:
                v['cmp'+str(mm)]=compare(v,succ,mm*.001)
            failures.append(v)
    assert len(failures)==448 and len(ok_grip)==101952
    return failures,ok_grip


def quant(x):
    return [float(y) for y in np.percentile(x,[10,50,90])] if len(x) else None


def match(rows,mm):
    keys='cmp'+str(mm)
    paired=[v for v in rows if v[keys] is not None]
    result=dict(sibling=sum(v['sibling']>0 for v in rows),n=len(paired))
    if paired:
        x=np.stack([v[keys] for v in paired])
        result.update(pre_ok=int(sum(v['pre']==0 for v in paired)),sibling_ok=float(x[:,0].sum()),
                      dx=quant([v['dx'] for v in paired]),sibling_dx=quant(x[:,1]),
                      tilt=quant([v['tilt'] for v in paired]),sibling_tilt=quant(x[:,2]),
                      abs_z_match_mm=quant(x[:,3]))
    return result


def summary(rows):
    def n(f):
        return int(sum(f(v) for v in rows))
    def cnt(key,m):
        return np.bincount([v[key] for v in rows],minlength=m).tolist()
    stages=np.bincount([int(np.searchsorted([1,8,32,100],v['t'])) for v in rows],minlength=5)
    table=np.zeros((4,4),int)
    for v in rows:
        table[v['pre'],v['end']]+=1
    prop=dict(n=len(rows),tasks=cnt('task',5),tags=cnt('tag',7),pre=cnt('pre',4),end=cnt('end',4),
              start=cnt('start',4),pre_end=table.tolist(),ages=stages.tolist(),
              has_other=n(lambda v:v['others']>0),has_win=n(lambda v:v['sibling']>0))
    for key in ('terminal_success','t1','pre_above','pre_near','pre_entered','ever','ever_near','ever_in',
                'ever_in_end','ever_close','never5','floor','x_oob','y_oob','timeout5','depth_end'):
        prop[key]=n(lambda v:v[key])
    for key in ('dx','tilt','z','last_dx','last_tilt','last_z','force','prev_force','step_mm','grip','max_grip',
                'change_grip','gap5','t','aligned_tail','zspan_mm','lateralspan_mm','drift_mm',
                'last25_grip_min','tail_zmin','min_xy','yaw'):
        prop[key+'_q']=quant([v[key] for v in rows if v[key] is not None])
    prop.update(aligned_lost=n(lambda v:v['ever'] and v['pre']!=0),
                in_lost=n(lambda v:v['ever_in'] and v['pre']!=0),
                no_close=n(lambda v:v['pre']!=0 and not v['ever_in']),
                pre_shift=n(lambda v:v['pre']==0 and v['end']!=0),
                aligned_far=n(lambda v:v['pre']==0 and v['pre_above']),
                both_aligned=n(lambda v:v['pre']==v['end']==0),
                gap20=n(lambda v:v['grip']>=20),gap50=n(lambda v:v['grip']>=50),
                last25_gap20=n(lambda v:v['last25_grip_min']>=20),
                stable_z=n(lambda v:v['zspan_mm']<1),
                stable_aligned=n(lambda v:v['aligned_tail']==26 and v['zspan_mm']<1),
                depth_only=n(lambda v:v['end']==0 and not v['depth_end']),
                tilt_out=n(lambda v:v['pre']>=2),xy_out=n(lambda v:v['pre']%2==1),
                z_contact=n(lambda v:v['pre']==0 and v['grip']<20),
                approach5=n(lambda v:v['never5'] and v['t']>=5),
                dx10=n(lambda v:v['dx']>=10),tilt5=n(lambda v:v['tilt']>=5),
                prior10=n(lambda v:v['prev_force'] is not None and v['prev_force']>=10),
                match={str(mm):match(rows,mm) for mm in (.5,1,2)})
    return prop


def report(rows,gaps):
    out=dict(total=summary(rows),success_grasp_max_q=quant(gaps),
             success_grasp_max20=int(np.sum(np.asarray(gaps)>=20)),success_count=len(gaps))
    for k,lab in enumerate(Y[1:],1):
        keep=[v for v in rows if v['kind']==k]
        out[lab]=dict(total=summary(keep),by_task=[summary([v for v in keep if v['task']==t]) for t in range(5)])
    force=[v for v in rows if v['kind']==1]
    out['slices']={name:summary([v for v in force if test(v)]) for name,test in (
        ('first',lambda v:v['t']==1),('later',lambda v:v['t']>1),
        ('pre_ok',lambda v:v['pre']==0),('pre_bad',lambda v:v['pre']!=0),
        ('pre_bad_near',lambda v:v['pre']!=0 and v['pre_near']),
        ('pre_bad_far',lambda v:v['pre']!=0 and not v['pre_near']))}
    return out


def run(root):
    path=Path('poseCheck104.json')
    source=json.loads(path.read_bytes())
    assert all(v['identical'] for v in source['records']) and source['totals']['different']==0
    rows,gaps=collect(root,source)
    result=report(rows,gaps)
    assert [result[k]['total']['n'] for k in Y[1:]]==[339,56,53]
    return dict(source=digest(path),tasks=TASKS,align=ALIGN,tags=TAGS,**result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
