"""Check independent status and accounting guards on real frozen proposal credentials."""
from pathlib import Path
import sys
import torch
import numpy as np
from cut_report import Tables,Cut,PROBE,TRIAL,GATE,NEW,SLOT,FIT,REVIEW,FIRST,OLD,evidence
from test_proposal_draw import reject


def run(work):
    slot=Cut(work,'pilot','-','-')
    alt=Tables(work)
    assert alt.actual==NEW and slot.actual==SLOT
    assert slot.pilot==20910 and [v for _,v in slot.parts]==[20100,20196,20292]
    a=evidence(work/'proposal76pilot.json',PROBE)
    reject(slot.check_pilot,a)
    assert a['decision']==TRIAL and a['gate']==GATE
    assert slot.bins==alt.bins and slot.sources==alt.sources
    bad=dict(backward='high',initial='1'*64)
    reject(slot.add,bad,{},None,[])
    p=dict(old=OLD,new=SLOT,gate=GATE,deciles=NEW,baseline=FIRST,fit=FIT,review=REVIEW,discarded=4000)
    for j,k in enumerate(p):
        out={**p,k:65536 if k=='discarded' else 'incorrect'}
        reject(slot.add,dict(backward='highest',initial=f'{j:064x}',proposal=out),{},None,[])
    reject(slot.add,dict(backward='highest',initial=f'{1:064x}',proposal=p),{},None,[])
    print('Pinned pilot, rejected swapped source and table, 8 malformed installation fields and repeated initial state')


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
