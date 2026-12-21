"""Check the two diagnostic streams separately and expose unrounded timeout counts."""
import json
from pathlib import Path
import sys
import torch
from isolate_timeout import MODES
from matched import sha
from state_risk import load
from target_calibration_report import check,compare


def detail(path):
    data=load(path)
    a,fail,mass,tickets,safety=check(data,by_cause=True)
    x=data['observations']
    assert x[:,2].max()<=375 and (x[x[:,4]>x[:,5],2]==375).all()
    def counts(group):
        return dict(starts=group['starts'],steps=group['mean_weighted_length'],
                    high_fraction=group['high_start_share'],mean_mass=group['mean_terminal_mass'],
                    safety=group['failure_weights']['safety'],timeout=group['failure_weights']['timeout'])
    result=dict(sha=sha(path),steps=a['steps'],copies=a['copies'],events=a['events'],
                submitted=data['total'],all_starts=counts(a['overall']),rj45=counts(a['by_task'][4]),
                timeout_by_task=[x['failure_weights']['timeout']['mass'] for x in a['by_task']])
    return result,data,fail,safety,tickets


def prefix_match(a,b,steps=8):
    """The first batch has no intervention before step 9. Compare its entire early outcome."""
    values=[]
    for data in (a,b):
        m=data['cfg']['n']
        x=data['observations']
        first=x[(x[:,0]<m)&(x[:,2]<=steps)]
        v=torch.zeros((m,3),dtype=torch.double)
        v[first[:,0].long()]=first[:,[2,4,5]]
        values.append(v)
    return int((values[0]!=values[1]).any(dim=1).sum())


def run(folder):
    out={}
    for seed,name,orig in [(512500,'calibration53','comboCalibration53'),
                           (612500,'calibrationRepeat53','comboRepeat53')]:
        base,control,F,S,idx=detail(folder.parent/name/'control.pt')
        before,ref,_,_,_=detail(folder.parent/orig/'combo.pt')
        assert ref['cfg']==control['cfg']
        result={'ordinary':base,'original_combo':before}
        for k,mode in MODES.items():
            d,a,f,s,t=detail(folder/f'{k}-{seed}.pt')
            assert a['diagnostic']==k and a['mode']==mode and a['cfg']==ref['cfg']
            assert a['reference']==before['sha'] and a['score_sha']==ref['score_sha']
            assert torch.equal(a['cells'],ref['cells']) and torch.equal(a['high'],ref['high'])
            bank=control if mode=='tree' else ref
            for field in ('issued','wanted','p','q'):
                assert torch.equal(a[field],bank[field])
            assert (t==idx).all()
            d['vs_control']={label:compare(x,y,a['pairs'].numpy(),idx) for label,x,y in
                             [('all',F,f),('safety',S,s),('timeout',F-S,f-s)]}
            if k=='reset':
                old=a
            if k in ('self','forward'):
                assert a['signature']==old['signature']
                d['same_terminations_as_reset']=torch.equal(a['observations'],old['observations'])
                d['different_before_intervention']=prefix_match(old,a)
            if k=='joint':
                assert a['signature']==ref['signature']
                d['same_terminations_as_original']=torch.equal(a['observations'],ref['observations'])
                d['different_before_intervention']=prefix_match(ref,a)
            result[k]=d
        out[seed]=result
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
