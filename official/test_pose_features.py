"""Synthetic boundaries and phase labels. Does not need simulation."""
import numpy as np
from pose_check import metrics,safety
from pose_features import describe,compare,summary,report

def build(start,end,kind,t=1,bottom=False):
    a=np.zeros((t,21),np.float32)
    a[:,2]=.008
    a[:,0]=.004
    a[:,12]=.5
    a[:,14]=.1
    a[-1,0]=end[0]
    a[-1,2:5]=end[1],end[2],end[2]
    a[-1,7]=51 if kind==1 else 50
    if kind==2:
        a[-1,14]=-.051
    pose=metrics(a)
    out=safety(a,pose)
    assert not out[:-1].any()
    f,o,s=out[-1]
    assert f==(kind==1) and o==(kind==2) and s==bottom
    z=describe(np.vstack((np.array(start,np.float32),pose)),.009,a,[0,f,o,s,kind==3])
    assert z['kind']==kind
    return dict(z,task=0,tag=4,others=1,sibling=1,cmp0=None,**{'cmp0.5':None,'cmp1':None,'cmp2':None})


def main():
    steps=[]
    for d in (0.,.0025):
        for a in (0.,.025):
            for e in (0.,.0025):
                for b in (0.,.025):
                    item=build((d,.014,a),(e,.001,b),1)
                    assert item['pre']==int(d>0)+2*int(a>0)
                    assert item['end']==int(e>0)+2*int(b>0)
                    steps.append(item)
    t=summary(steps)
    assert t['pre_end']==[[1]*4 for _ in range(4)] and t['pre_shift']==3
    x=build((.0001,.015,.001),(.0001,.0009,.024),1,bottom=True)
    assert x['terminal_success'] and x['pre']==0 and x['end']==0
    b=build((.001,.009,0),(.01,-.051,.02),2,t=12)
    assert b['floor'] and b['pre']==1
    time=build((.008,.03,0),(.001,.002,0),3,t=375)
    assert time['timeout5'] and time['drift_mm']>5
    good=np.array([[.01,.07,0],[.004,.014,.001],[.001,.014,0],[.0002,0,0]])
    assert compare(dict(z=0),[good]) is None
    assert compare(dict(z=14),[good])[0]==0 and compare(dict(z=14),[good])[1]==4
    x['cmp1']=compare(dict(z=14),[good])
    r=report([x,b,time],[1,2,3])
    assert r['force']['total']['match']['1']['n']==1 and r['timeout']['total']['depth_only']==1
    assert r['outside']['total']['floor']==1 and r['outside']['by_task'][1]['n']==0
    print('alignment boundaries, contact+success, out-of-bounds, time-out and depth matching OK')


if __name__=='__main__':
    main()
