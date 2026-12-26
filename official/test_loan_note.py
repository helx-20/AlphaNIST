"""Checks against the archived pilot. No pilot row is part of the actual paired test."""
from copy import deepcopy
from pathlib import Path
import json,sys
from loan_note import verify,tag,NAMES,allowance


def fixture():
    import numpy as np
    import torch
    import loan_note as note
    from loan_stats import aggregate,vector
    from test_loan_stats import fixture as batch
    torch.set_num_threads(2)
    items=[batch(k) for k in [47,61,93,115]]
    rows=[]
    proofs=[]
    for i,u in enumerate(items*2):
        rec=dict(index=note.PILOT+i//2,rank=i%2,file=100+i,initial=200+i,rng=300+i,gpu=i%2,
                 counts=u['use'].sum(0).tolist(),reference=int(u['base'][0]),new=u['denominator'],
                 full=12000,draws=82000,quota=u['quota'],union=len(u['use']),allocation=u['usage'].tolist(),
                 history=u['history'].tolist(),ties=u['ties'].tolist(),eligible=u['eligible'].tolist())
        rows.append(rec)
        proofs.append(note.signed_record(dict(t=note.FIRST,paths=3,full_gap=0.,reference_norm=2.,difference_norm=0.,
                                             both_zero=False,nonzero_mass=3,full_relative=0.),rec))
    m=np.stack([vector(x) for x in items*2]).reshape(4,2,17).sum(1)
    j=dict(mode='pilot',count=4,version=note.CODE,head=note.FITTED,early=8,source='new8',refit=note.LOG,
           policy=note.POLICY,risk=note.RISK,table=note.LAW,pin=note.POLICY_PIN,fit=note.FIT_LOG,prior=note.PRIOR,
           nets=note.NETS,max_copy=0.,max_forecast=0.,holdout=note.HOLD,decision=note.PIN,
           center=dict(sha=note.CENTER),checks=len(note.CHECK),reference_window=[note.FIRST,note.STOP],
           times=note.CLOCK,window=[note.FIRST,note.LAST],horizon=note.END,arms=NAMES,records=rows,
           detail=aggregate(items*2),measure=m.tolist(),max_gap=0.,proofs=proofs,stats=None)
    return json.loads(json.dumps(j,allow_nan=False))


def run(folder):
    j=fixture() if folder is None else json.loads((folder/'loan76pilot.json').read_bytes())
    assert j['mode']=='pilot'
    r=verify(j)
    print('pilot',r['reference'],r['openings'],r['union'])
    x=[40.,100.,5., 2.,10.,.5, 3.,20.,.7, 5.,25.,.75, 6.,19.,1.]
    assert abs(allowance(x,2,0,1)-(42.*90./(45.*75.)-1.))<1.e-12
    assert abs(allowance(x,3,2,2)-(45.*4.25/(46.*4.)-1.))<1.e-12
    assert allowance(x,3,2,1)<0.
    x[-2]=100.
    assert allowance(x,3,2,1) is None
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
        x['decision']='0'*64
    def wrong_count(x):
        x['records'][0]['history'][0][0]+=1
    def first_offer(x):
        x['records'][2]['allocation'][0][1][0]+=1
    def last_cost(x):
        x['records'][3]['allocation'][-1][2][5]+=1
    def missing_second(x):
        x['records'][2]['allocation'][1][2][4]+=1
    def total(x):
        x['detail']['band_detail'][0]['n']+=1
    def band(x):
        x['detail']['by_band']['shared']['raw'][0]+=5.
    def nested(x):
        x['detail']['changes'][k]['history'][2]+=1
    def clock(x):
        x['detail']['slots'][1][3][1]+=1
    def denominator(x):
        x['records'][0]['full']=0
    def duplicate(x):
        x['proofs'].append(deepcopy(x['proofs'][0]))
    def missing(x):
        x['proofs']=[g for g in x['proofs'] if g['index']!=23910]
    def single(x):
        x['proofs'][0]['reference_norm']=0.
        x['proofs'][0]['difference_norm']=1.
    def units(x):
        x['proofs'][0]['nonzero_mass']=-1
    for change in (duplicate,missing,single,units,source_count,overlap,phase,movement,schedule,predictor,versions,wrong_count,first_offer,last_cost,missing_second,total,clock,band,nested,denominator):
        z=deepcopy(j)
        change(z)
        try:
            verify(z)
        except AssertionError:
            continue
        raise AssertionError(change.__name__)


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    print('LOAN_NOTE_OK')
