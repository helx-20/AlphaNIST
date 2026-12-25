"""Checks against the archived pilot. No pilot row is part of the actual paired test."""
from copy import deepcopy
from pathlib import Path
import json,sys
from pace_note import verify,tag,NAMES,allowance


def run(folder):
    j=json.loads((folder/'pace76pilot.json').read_bytes())
    assert j['mode']=='pilot'
    r=verify(j)
    print('pilot',r['reference'],r['openings'],r['union'],r['nominal'])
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
        x['records'][0]['c_before']+=1
    def first_offer(x):
        x['records'][2]['allocation'][0][1]+=1
    def last_cost(x):
        x['records'][3]['allocation'][-1][15]+=1
    def missing_second(x):
        x['records'][2]['allocation'][1][10]+=1
    def total(x):
        x['detail']['mismatch'][0]+=1
    def clock(x):
        x['detail']['slots'][1][3][1]+=1
    def denominator(x):
        x['records'][0]['full']=0
    def duplicate(x):
        x['proofs'].append(deepcopy(x['proofs'][0]))
    def missing(x):
        x['proofs']=[g for g in x['proofs'] if g['index']!=18910]
    def single(x):
        x['proofs'][0]['reference_norm']=0.
        x['proofs'][0]['difference_norm']=1.
    def units(x):
        x['proofs'][0]['nonzero_mass']=-1
    for change in (duplicate,missing,single,units,source_count,overlap,phase,movement,schedule,predictor,versions,wrong_count,first_offer,last_cost,missing_second,total,clock,denominator):
        z=deepcopy(j)
        change(z)
        try:
            verify(z)
        except AssertionError:
            continue
        raise AssertionError(change.__name__)


if __name__=='__main__':
    run(Path(sys.argv[1]))
    print('PACE_NOTE_OK')
