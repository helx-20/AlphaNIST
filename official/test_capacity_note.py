"""Nomination order, occupancy and lineage checks on synthetic and real short trials."""
from copy import deepcopy
from pathlib import Path
import json,sys
from capacity_note import verify,tag,NAMES,digest,bind,CODE,LOG,HOLD,CENTER,CLOCK,FIRST,STOP,END,PILOT,parameters
from capacity_stats import aggregate
from capacity_check import Replay
from stream_evidence import inspect,vector
from test_stream_evidence import mock
from rank_slices import unit_rows,breakdown
import numpy as np
import torch


def fake():
    name='new8'
    r,f,j=mock(8,True,capacity=name,span=48)
    q=inspect(r,f,j,8,None,False,Replay(name,j.pool),limit=32)
    d=aggregate([q]*8,name)
    data=np.repeat((2*vector(q))[None],4,0)
    records=[]
    proofs=[]
    for i in range(PILOT,PILOT+4):
        for b in range(2):
            t=str((i,b))
            records.append(dict(index=i,rank=b,gpu=b,file=t,rng=t,initial=t,counts=r['counts'],
                                new=r['births'],reference=r['refs'],union=r['union'],quota=q['quota']))
            proofs.append(dict(index=i,rank=b,gpu=b,t=FIRST,paths=8,reference_norm=1.,
                               both_zero=False,difference_norm=0.,full_gap=0.,full_relative=0.,nonzero_mass=1))
    z=dict(mode='pilot',count=4,version=CODE,decision='trial',early=8,source=name,refit=LOG,
           holdout=HOLD,center=dict(sha=CENTER),times=list(CLOCK),window=[FIRST,STOP],horizon=END,
           arms=NAMES,detail=d,measure=data.tolist(),records=records,proofs=proofs,max_gap=0.,stats=None)
    from refit_check import Replay as Original
    from refit_stats import aggregate as collect
    r0,f0,j0=mock(8,True,span=48)
    q0=inspect(r0,f0,j0,8,None,False,Original())
    rank=breakdown(unit_rows(f0,r0),collect([q0]))
    return z,name,'trial',rank


def run(folder):
    if folder is None:
        j,source,pin,rank=fake()
        import io,contextlib
        from capacity_note import render
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            render(dict(j,stats=dict(viable=None,scales={})),j['detail'],dict(ranked=rank),source)
        assert '仅' in captured.getvalue()
    else:
        j=json.loads((folder/'capacity76pilot.json').read_bytes())
        pin=digest(folder/'trial76formal.json')
        source=bind(folder/'trial76formal.json',pin)
    assert j['mode']=='pilot'
    r=verify(j,source,pin)
    print('pilot',r['reference'],r['openings'],r['union'],r['quota'])
    e=NAMES[0]
    k=tag(NAMES,3,0)
    def source_count(x):
        x['measure'][0][4]+=1
    def overlap(x):
        x['detail']['overlap'][0][3]-=1
    def phase(x):
        x['detail']['schedules'][e]['by_phase'][0]['parts'][0][1]+=1
    def movement(x):
        x['detail']['changes'][k]['movement'][0][7]=1.e12
    def schedule(x):
        x['records'][2]['index']+=1
    def predictor(x):
        x['detail']['schedules'][e]['by_task'][1]['pred'][1]*=-1.
        x['detail']['schedules'][e]['by_task'][1]['pred'][0]+=1
    def versions(x):
        x['decision']='other'
    def duplicate(x):
        x['proofs'].append(deepcopy(x['proofs'][0]))
    def missing(x):
        x['proofs']=[g for g in x['proofs'] if g['index']!=PILOT]
    def single(x):
        x['proofs'][0]['reference_norm']=0.
        x['proofs'][0]['difference_norm']=1.
    def units(x):
        x['proofs'][0]['nonzero_mass']=-1
    def wrongcap(x):
        x['detail']['schedules'][e]['lack']+=1
    def newonly(x):
        x['detail']['changes'][k]['large_first']['new']['large']+=1
    def source_name(x):
        x['source']='other'
    for change in (source_name,wrongcap,newonly,duplicate,missing,single,units,source_count,overlap,phase,movement,schedule,predictor,versions):
        z=deepcopy(j)
        change(z)
        try:
            verify(z,source,pin)
        except AssertionError:
            continue
        raise AssertionError(change.__name__)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    print('CAPACITY_NOTE_OK')
