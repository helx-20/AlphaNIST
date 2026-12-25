"""Checks against the archived pilot. No pilot row is part of the actual paired test."""
from copy import deepcopy
from pathlib import Path
import json,sys
from cadence_note import verify,tag,NAMES


def run(folder):
    j=json.loads((folder/'cadence79pilot.json').read_bytes())
    assert j['mode']=='pilot'
    r=verify(j)
    print('pilot',r['reference'],r['openings'],r['union'],r['nominal'])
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
    def timer(x):
        x['records'][1]['ms'][0]*=2
    def space(x):
        x['records'][2]['capacity'][1]+=1
    def duplicate(x):
        x['proofs'].append(deepcopy(x['proofs'][0]))
    def missing(x):
        x['proofs']=[g for g in x['proofs'] if g['index']!=16910]
    def single(x):
        x['proofs'][0]['reference_norm']=0.
        x['proofs'][0]['difference_norm']=1.
    def units(x):
        x['proofs'][0]['nonzero_mass']=-1
    for change in (duplicate,missing,single,units,source_count,overlap,phase,movement,schedule,predictor,versions,timer,space):
        z=deepcopy(j)
        change(z)
        try:
            verify(z)
        except AssertionError:
            continue
        raise AssertionError(change.__name__)


if __name__=='__main__':
    run(Path(sys.argv[1]))
    print('CADENCE_NOTE_OK')
