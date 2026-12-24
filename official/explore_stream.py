"""Verify identical initial draws and common reset random numbers across three paired methods."""
import json
from pathlib import Path
import sys

import torch

from explore_condition import allowed,CANDIDATE,SELECTED,CONTROL,CHOICE,FIRST
from replica_build import SMOKE
from replica_metric import label
from replica_stream import paired,read,WIDTH
from state_risk import digest
from target_training import fingerprint


def audit(root,first,stamp):
    n=36 if first==SMOKE else 5000
    work=Path('.')
    assert allowed(work,stamp,CANDIDATE,first,n)=='history'
    check=json.loads(Path('exploreCondition63.json').read_bytes())
    ref=paired(root,work,SELECTED,first,n)
    new=paired(root,work,CANDIDATE,first,n)
    assert new['models'][CONTROL]==ref['models'][CONTROL] and new['sources'][CONTROL]==ref['sources'][CONTROL]
    data=[]
    for method,d in ((SELECTED,ref),(CANDIDATE,new)):
        a=work/f'Search{method.capitalize()}S{first}U{n}.json'
        assert digest(a)==d['sources'][method]
        data.append(json.loads(a.read_bytes()))
    if first in FIRST:
        for m in (CONTROL,SELECTED):
            assert ref['models'][m]==check['models'][label(m,first,59000)]
    comparison=[]
    for j in (0,1):
        a,b=[read(root,d,j) for d in data]
        assert a['material']==b['material'] and a['initial']==b['initial']
        assert torch.equal(a['p'],b['p']) and torch.equal(a['q'],b['q'])
        count=min(len(a['u']),len(b['u']))
        assert torch.equal(a['u'][:count],b['u'][:count]) and count>=WIDTH
        assert (a['slot'][:WIDTH]==b['slot'][:WIDTH]).all()
        comparison.append(dict(seed=j+first,common=count,initial=a['initial'],stream=fingerprint([a['u'][:count]]),
                               common_slot=int((a['slot'][:count]==b['slot'][:count]).sum())))
    return dict(condition=stamp,choice=CHOICE,exploratory=True,first=first,updates=n,
                history_to_uniform=new,selected_to_uniform=ref,history_to_selected=comparison)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(audit(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),allow_nan=False,indent=2))
