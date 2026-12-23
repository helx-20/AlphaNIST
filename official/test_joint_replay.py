"""No simulator required. Check first-intervention boundaries and paired estimands."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from guard import execute,limits
from wrist_replay import apply,first,seed_for,build,MODELS,CASES
from joint_tape import prefix,merge,unpack
from joint_effect import effects,assemble,concordance,timed_out,report


def test():
    build(Path(__file__).with_name('evaluate.py'))
    assert len(set(seed_for(s,t) for s in range(8741,8749) for t in range(375)))==3000
    b=limits('cpu',.9)
    raw=torch.zeros(4,5,8)
    raw[...,1]=-9
    raw[...,7]=10
    raw[0,0,6]=b[6]
    raw[0,1,6]=b[6]+1
    raw[1,2,6]=-b[6]-1
    raw[2,3,6]=b[6]+3
    raw[3,4,6]=b[6]+1
    length=torch.tensor([1,3,2,2,4])
    f=first(raw,length,b)
    assert f.tolist()==[0,1,2,0,4]
    c=apply(raw,b,'full')
    assert torch.equal(c,apply(raw,b,'repeat')) and torch.equal(c,execute(raw,b))
    free=apply(raw,b,'release')
    assert torch.equal(c[...,:6],free[...,:6]) and torch.equal(raw[...,6:],free[...,6:])
    x=dict(raw=raw,length=length,bound=b,noise=torch.zeros_like(raw),first=f)
    y=deepcopy(x)
    y['raw'][0,2,4]=.02
    y['raw'][2,2,3]=.5
    z=prefix(x,y,'release')
    assert z['commands'].tolist()==[1,0,1,2,3] and z['error'].tolist()[2]<.021
    assert merge([z,z])['different']==2 and merge([z,z])['over_point1']==0
    altered=deepcopy(x)
    altered['raw'][1:,1,4]=.2
    assert merge([prefix(x,altered,'repeat')])['different']==0
    repeat=merge([prefix(x,altered,'repeat',full_repeat=True)])
    assert repeat['commands']==int(length.sum()) and repeat['over_point1']==1
    r=unpack(dict(lane=[0,1,2],length=[1,2,3],excluded=0,
                  flags=['abnormal','assembly_contact_force','oob','success','time_out'],
                  outcome=[[1,0,0,1,0],[0,0,0,1,1],[0,0,0,0,1]]),h=3,n=3)
    assert r['category'].tolist()==[1,0,2]
    row=dict(category=np.zeros(2560,dtype=int),length=np.full(2560,90),
             flags=np.zeros((2560,5),dtype=int),first=np.zeros(2560,dtype=int))
    row['length'][512:1024]=151
    q=assemble([row]*8)
    assert q['flags'].shape==(20480,5)
    assert q['length'][4096]==151 and q['length'][512]==90
    assert report(q)['all']['by100']==16384
    n=50
    a=dict(category=np.zeros(n,dtype=int),length=np.full(n,91),flags=np.zeros((n,5),dtype=int),
           first=np.zeros(n,dtype=int))
    data={k:{case:deepcopy(a) for case in CASES} for k in MODELS}
    for m,case in [('plain55','release'),('plain59','full'),('plain59','repeat')]:
        v=data[m][case]
        v['category'][0]=2
        v['length'][0]=375
        v['first'][0]=2
    late=data['plain59']['full']
    assert timed_out(a,late,a)['success55_1_100']['outcomes']==[1,0,0]
    d=concordance(late,a)
    assert d['all']['transition'][2][0]==1 and d['both_never']['success_flips']==0
    results=effects(data,np.arange(50).reshape(5,10),100)
    assert results['plain_change_release_by375']['net']==2
    assert results['plain_change_release_by375']['macro']['pp']==4.
    assert results['plain_change_release_timeout']['net']==-2
    assert results['plain_change_repeat_by375']['net']==0
    assert results['fixed_change_release_by375']['net']==0
    assert results['plain_change_vs_repeat_by375']==results['plain_change_release_by375']
    # A second full-cap replay that differs from the first at age 59.
    data['plain59']['repeat']=deepcopy(a)
    z=effects(data,np.arange(50).reshape(5,10),100)
    assert z['plain59_repeat_by375']['net']==1
    assert z['plain59_vs_repeat_by375']['net']==0
    assert z['plain59_vs_repeat_by375']['macro']['interval']==[0.,0.]
    assert z['plain55_vs_repeat_by375']['net']==-1
    assert z['plain_change_vs_repeat_by375']['net']==1
    assert z['plain_change_vs_repeat_timeout']['net']==-1
    assert z['plain_change_repeat_by375']['net']==1
    assert z['plain_change_release_by375']==results['plain_change_release_by375']
    print('JOINT_REPLAY_OK')


if __name__=='__main__':
    test()
