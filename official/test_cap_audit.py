"""Synthetic terminal collisions and paired crossing times."""
import numpy as np
from cap_audit import transitions,data


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('unexpected acceptance')


def test_tally():
    c=[0,0,0,1,0]
    t=[0,0,0,0,1]
    s=[0,1,1,1,0]
    a=np.array([c,c,t,t,t,s,c,c])
    b=np.array([c,t,s,s,s,t,s,[0,1,0,1,1]])
    la=np.array([14,3,375,375,375,56,7,7])
    lb=np.array([14,375,35,18,311,375,8,375])
    h=np.array([[0,0],[1,3],[35,1],[13,10],[0,0],[5,7],[0,0],[375,127]])
    ans=transitions(a,b,la,lb,h)
    assert ans['table']==[[1,2,1],[0,0,1],[0,3,0]]
    q=ans['time_to_hazard']
    assert q['same_later_none']==[1,1,1] and q['joints']==[1,1,0,1,0,0,0]
    assert q['step_sum']==48 and q['end_sum']==53
    assert q['hazards']==[0,3,3] and q['multi_hazard']==3
    assert ans['changed_no_cross']==2 and ans['unmatched_length_no_cross']==2
    assert ans['all_episodes']['same_later_none']==[2,3,3]
    for pair in ((0,1),(3,0),(4,128),(36,1),(-1,2),(13,-1)):
        hn=h.copy()
        hn[2]=pair
        reject(transitions,a,b,la,lb,hn)
    xx=a.copy()
    xx[0,4]=1
    reject(transitions,xx,b,la,lb,h)
    xx=a.copy()
    xx[3,:]=0
    reject(transitions,xx,b,la,lb,h)


def test_pair():
    def trial(n):
        return dict(seed=123,model='unit',sha='sha',initial='init',names=['rj45'],flags=['x'],
                    lane=[0],task=[0],start_xy_z_tilt=[[.1,0.,.2]],tag=[1],slots=[n],outcome=[[0,1,0,1,0]],
                    length=[12],first_cross_09=[[1,2]])
    def obj(x):
        return dict(info={'tasks':['rj45']},trials=[x])
    data(obj(trial(7)),obj(trial(7)))
    for field in ('seed','model','sha','initial','names','flags','lane','task','start_xy_z_tilt','tag','slots'):
        bad=trial(7)
        bad[field]=None
        reject(data,obj(trial(7)),obj(bad))


if __name__=='__main__':
    test_tally()
    test_pair()
    print('paired outcomes, crossings and mismatches verified')
