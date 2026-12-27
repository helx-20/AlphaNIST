"""Holdout and calibration are read-only and cannot exchange rows in the final report."""
import copy
import numpy as np
from hermite_note import (inference,calibration,choose,old,verify,lock_sha,headline,render,
                          NICK,KEYS,split,FIRST,SECOND,THIRD,POLICY,CODE,NAMES,WIDTHS,EPOCHS)


def mock():
    gen=np.random.default_rng(4213)
    cal=[]
    prep=[]
    checks=[]
    cards=[]
    for i in range(FIRST,THIRD+96):
        for j in (0,1):
            tag=split(i)
            rec=dict(index=i,rank=j,sha=str((i,j)),rows=180,paths=3,replay=2.e-7)
            cards.append(dict(index=i,rank=j,rows=dict(reference=dict(rec))))
            if tag=='test':
                checks.append([i,j,2.e-7,1.e-8])
            elif tag=='calibrate':
                cal.append(dict(rec,sum=[[13.,2.8,9.,.01],[1.,.12,.94,.001]]))
            else:
                prep.append(dict(rec,role=tag,projection=3.e-7))
    hist=[]
    for w in WIDTHS:
        for j in range(1,EPOCHS+1):
            b=float(w-j)
            hist.append(dict(width=w,epoch=j,phi=32.,projection=b,score=b*b/32.))
    fit=dict(history=hist,selected=choose(hist),validation=32*180,scale=dict(rows=128*180))
    alpha=calibration(np.asarray([p['sum'] for p in cal]))
    locked=dict(pilot=False,center='center',version=CODE,policy=POLICY,alpha=alpha,
                calibration=cal,preparation=prep,training=fit)
    v=gen.uniform(.99,1.01,(192,38))
    v[:,:6]*=[6.,360.,400.,150.,240.,120.]
    u=v[:,6:].reshape(192,4,2,4)
    u[:,0]*=[[90.,20.,90.,.03],[360.,70.,330.,.02]]
    u[:,1:]*=[[20.,4.,18.,.012],[70.,9.,40.,.02]]
    d=dict(mode='formal',count=192,reference='pin',held_out=[SECOND,THIRD+96],policy=POLICY,lock=lock_sha(locked),
           checks=checks,locked=locked,max_replay=2.e-7,max_projection=3.e-7,measure=v.tolist(),
           stats=inference(v.reshape(2,96,38),alpha,65))
    f=dict(mode='formal',count=288,policy=POLICY,version=CODE,center=dict(sha='center'),arms=NAMES,
           records=cards,measure=np.r_[np.zeros((96,14)),old(v)].tolist())
    return d,f


def main():
    d,f=mock()
    verify(d,f,'pin',65)
    s=render(d,[('ref.json','pin')])
    assert '22 项' in s and '逐步校正' in s and '52,387' in s
    e={k:dict(lower=-.52,upper=-.45) for k in NICK}
    e['combined_net']['upper']=-.50
    assert '尚不能确认' in headline(e)
    e['combined_net']['upper']=-.50000001
    assert '净收益' in headline(e)
    for i in range(8):
        bad,r=copy.deepcopy((d,f))
        if i==0:
            bad['checks'][-1][0]-=1
        if i==1:
            bad['locked']['training']['selected']['epoch']=7
        if i==2:
            bad['stats']['scales']['raw']['rho']['lower']+=.08
        if i==3:
            bad['reference']='other'
        if i==4:
            bad['locked']['alpha']*=2.
            bad['lock']=lock_sha(bad['locked'])
        if i==5:
            r['measure'][-1][4]+=1.
        if i==6:
            r['records'][102]['rows']['reference']['sha']='b'
        if i==7:
            bad['measure'][126][13]+=.5
        try:
            verify(bad,r,'pin',65)
        except AssertionError:
            continue
        raise AssertionError(i)
    print('HERMITE_NOTE_OK')


if __name__=='__main__':
    main()
