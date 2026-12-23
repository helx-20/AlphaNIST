"""Strict equality, empty strata, unequal task sizes and rerun deviations."""
from pathlib import Path
import sys
import numpy as np

from route_benefit import summarize,common
from route_evidence import read
from route_selection import baseline,direct
from route_tables import DEV


def test():
    x=np.float32(.25)
    y=np.nextafter(x,np.float32(1.))
    t=np.array([0,0,1,2,3,4])
    a=np.array([0,1,2,0,0,0])
    b=np.array([1,0,0,0,2,0])
    # Gains in the two high rows, losses among the low rows. The rerun loses one gain.
    real=a.copy()
    real[2]=0
    d=dict(old=a,new=b,start=real,step=b,task=t,score=np.array([x,y,y,x,x,x]),
           start_changed=np.zeros(6,bool),step_changed=np.ones(6,bool))
    z=summarize(d,'start',float(x))
    assert z['high']['n']==2 and z['low']['n']==4
    assert z['high']['new_old']['gains']==2 and z['low']['new_old']['losses']==2
    p=z['splice']
    assert p['vs_old']['net']==p['vs_new']['net']==2
    assert p['vs_old']['pp']==p['vs_new']['pp']==30 and p['actual_minus_splice']['pp']==-10
    assert z['whole']['actual_old']['pp']==20
    assert summarize(d,'start',0.)['low']['n']==0
    assert summarize(d,'start',float(y))['high']['n']==0
    assert 'splice' not in summarize(d,'step',.25)


def missing_lane():
    spec=dict.fromkeys(('old','risk','bank','seed','split','source'),0)
    def case(mode):
        ix=np.arange(7)[1 if mode=='step' else 0:]
        x=np.array([.25,.1,.3,.2,.8,.25,.5],np.float32)[ix]
        route=(x>.25).astype(int)
        trace=dict(switches=route*0,initial_new=route,new=route*12)
        return dict(initial='verified',spec=spec),dict(lane=ix,task=ix%5,slot=ix*3,start=x,
               length=np.full_like(ix,12),y=ix%3,trace=trace)
    data={m:case(m) for m in ('old','new','step','start')}
    levels={'step':.25,'start':.25}
    out=common(data,levels)
    assert out['slot'].tolist()==[3,6,9,12,15,18]
    assert summarize(out,'start',.25)['high']['n']==3
    for key in ('slot','start','initial_new'):
        bad=dict(data)
        bad['start']=case('start')
        x=bad['start'][1]
        if key=='initial_new':
            x['trace'][key][5]=1
        else:
            x[key][5]+=1
        try:
            common(bad,levels)
        except AssertionError:
            continue
        raise ValueError('Mismatch accepted')


def pilot(root):
    name='poolplain55'
    k=DEV[0]
    runs=dict(old=baseline(root,k),new=direct(root,name,k))
    levels={'step':.05,'start':.05}
    for m,v in levels.items():
        runs[m]=read(root,name,m,v,k)
    x=common(runs,levels)
    for m,v in levels.items():
        d=summarize(x,m,v)
        assert d['whole']['n']==20480 and d['high']['n']==3407
        assert d['whole']['actual_old']['net']==(-18 if m=='start' else 1)
    extra=summarize(x,'start',.05)
    a=extra['splice']['actual_minus_splice']
    assert (a['gains'],a['losses'],a['net'])==(218,221,-3)
    assert extra['high']['actual_new']['gains']==107 and extra['low']['actual_old']['losses']==110
    x['score'][0]=np.float32(-.0001)
    try:
        summarize(x,'step',.05)
    except AssertionError:
        return
    raise AssertionError('Invalid first score accepted')


if __name__=='__main__':
    test()
    missing_lane()
    if len(sys.argv)==2:
        pilot(Path(sys.argv[1]))
    print('First-score partition and endpoint accounting checked.')
