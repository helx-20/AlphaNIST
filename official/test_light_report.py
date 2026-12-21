"""Replay a synthetic four-lane audit and challenge fork and loss identities."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
from test_light_split import trace
from light_report import billing, forks, summarize_bills, COVERAGE


def rejected(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('invalid record accepted')


def ledger():
    rows=torch.tensor([
        [1,1,5,1,.25,.25,1],
        [2,1,5,1,.25,.25,0],
        [3,1,5,1,.5,.5,0],
        [4,4,7,1,float(np.float32(4/3)),float(np.float32(4/3)),1],
        [5,5,8,1,1.,1.,1],
        [349*4096+6,6,9,0,1.,1.,1]],dtype=torch.double)
    data=dict(fields=list(COVERAGE),n=4096,loss=True,ticks=352,rows=rows,
              step_draws=torch.tensor([[100000,131072,31072]]*11))
    counts=torch.zeros(3,8192,8,dtype=torch.long)
    counts[0,5,2:4]=3
    counts[2,7,2:4]=1
    counts[1,8,2:4]=1
    counts[1,9,2]=1
    def check(mode='tree'):
        return billing(data,1,352,mode,dict(counts=counts))
    b=check()
    s=summarize_bills(b)
    assert s['any']['events']==6 and s['safety']['roots']==3 and s['timeout']['slots']==1
    assert s['safety']['root_ess']<3 and s['safety']['slot_ess']==s['safety']['root_ess']
    rejected(lambda:check('control'))
    rows[2,4:6]=.75
    rejected(check)
    rows[2,4:6]=.5
    rows[2,5]=.55
    rejected(check)
    rows[2,5]=.5
    rows[5,0]-=4096
    rejected(check)
    rows[5,0]+=4096
    rows[2,2]=7
    rejected(check)


def events(folder):
    trace(folder)
    data=torch.load(folder/'tree-0.pt',map_location='cpu',weights_only=True)
    slots=data['slot_totals']
    def check():
        return forks(data,0,512,slots['cells'],slots)
    report,bucket=check()
    assert report['repeated'] and report['four'] and report['cuts'] and bucket[:,:,0].sum()==512*4096
    data['dropped'][0]+=1
    rejected(check)
    data['dropped'][0]-=1
    data['rows'][0,0]=0
    rejected(check)


if __name__=='__main__':
    torch.set_num_threads(1)
    ledger()
    with TemporaryDirectory() as tmp:
        events(Path(tmp))
    print('LIGHT_REPORT_OK')
