"""Exercise all pilot gates on archived small runs with synthetic extra fields."""
from copy import deepcopy
from pathlib import Path
import json
import sys

from paired_pilot import pilot
from search_trial import Trial


def reject(f):
    try:
        f()
    except (AssertionError,KeyError):
        return
    raise AssertionError('accepted incompatible pilot')


def load(folder,method,n):
    return json.loads((folder/(Trial(method,966,n).stem+'.json')).read_text())


def check(folder,parallel):
    ref=load(folder,'ordinary',36)
    broad=load(parallel,'broad',36)
    for name in ('softtime','retainbroad','protect','protectret'):
        t=Trial(name,966,36)
        r=deepcopy(broad)
        r.update(name=name,stem=t.stem)
        for rank in r['ranks']:
            f=rank['forks']
            if name=='softtime':
                f['temporal']=dict(low=dict(frames=4*f['copies']))
            if name in ('retainbroad','protectret'):
                f['retained']=dict(draws=f['cuts'])
            if name.startswith('protect'):
                f['protection']=dict(by_task=[dict(drawn=dict(n=x['copies'])) for x in f['by_task']])
        pilot(t,r,ref)
        r['ranks'][0]['forks']['copies']+=1
        reject(lambda:pilot(t,r,ref))
    ref=load(folder,'history',128)
    for name in ('strata','stratarisk','weaklong','celllong'):
        t=Trial(name,966,128)
        r=load(folder,'bandweak',128)
        r.update(stem=t.stem,name=t.name,proposal_mix=0 if name=='strata' else .5,order='task')
        if name in ('weaklong','celllong'):
            cell=name=='celllong'
            r.update(cell_prior=cell,variance_factor=cell,half_life_updates=900,
                     slot_prior=32 if cell else 8,cost_exponent=.5)
            for field,x in [('half_life_updates',300),('slot_prior',100),('variance_factor',not cell)]:
                bad=deepcopy(r)
                bad[field]=x
                reject(lambda:pilot(t,bad,ref))
        if name=='strata':
            for rank in r['ranks']:
                for v in rank['history']:
                    v.update(min_ratio=1.,max_ratio=1.)
        pilot(t,r,ref)
        r['ranks'][0]['history'][1]['max_ratio']=2.5
        reject(lambda:pilot(t,r,ref))
    print('PILOT_OK')


if __name__=='__main__':
    check(Path('.'),Path(sys.argv[1]))
