"""Check exact window closure, censoring and split reconciliation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from balanced_report import pairs


def test(root):
    totals=np.zeros((10,3,5,3),dtype=np.int64)
    for rank in range(2):
        events=[]
        codes=[]
        for i in range(10):
            t=3168+3200*i
            task=(rank+i)%5
            events.append([t,task,20,30,50,.47,.02,.01])
            record=[]
            for j,duration in enumerate((32,33,16)):
                end=t+duration
                fail=(j==0 or (j==1 and i%2==0))
                b=0 if j<2 else 2
                for tick in range(t+1,min(32000,end)+1):
                    totals[(tick-1)//3200,b,task]+=np.array([1,tick==end,fail and tick==end])
                record.append(2*end+int(fail) if end<=32000 else 0)
            codes.append(record)
        torch.save(dict(ticks=32000,rank=rank,events=torch.tensor(events),end=torch.tensor(codes)),
                   root/f'pairs-{rank}.pt')
    lines=[]
    for i,x in enumerate(totals):
        x[1,:,0]=4000000
        x[1,0,0]+=8192*3200-x[:,:,0].sum()
        x[1,:,1]=50000
        x[1,:,2]=1000
        w=np.array([.5,1.,2.])
        risk=[]
        for a in x.transpose(1,0,2):
            s,d,f=map(int,a.sum(0))
            ws,wd,wf=(w@a).tolist()
            risk.append(dict(steps=s,done=d,failed=f,weighted_steps=ws,weighted_failed=wf,
                             step_ess=float(ws**2/((w*w)@a[:,0]))))
        lines.append(f'RISK_WINDOW {3200*(i+1)} {risk}')
        lines.append(f'SPLIT_BUCKETS {3200*(i+1)} {x.tolist()}')
    lines.append('SPLIT_FINAL 32000 20 [10, 10]')
    log=root/'applied.log'
    log.write_text(chr(10).join(lines))
    r=pairs(log,root/'pairs',20)
    assert r['source']['done']==20 and r['copy']['done']==18
    assert r['weights']['all']['steps']==262144000
    assert r['all_pairs']['src_fail_by_copy_fail']==[[0,0],[8,10]]
    assert r['all_pairs']['settled_pairs']==18
    assert r['weights']['branch']['steps']==20*32+18*33+2*32
    assert r['weights']['branch']['failed']==30
    assert r['survivor']['failed']==0
    # Corrupt a single status while keeping the aggregate log unchanged.
    data=torch.load(root/'pairs-1.pt',weights_only=True)
    data['end'][0,0]-=1
    torch.save(data,root/'pairs-1.pt')
    try:
        pairs(log,root/'pairs',20)
    except AssertionError:
        return
    raise RuntimeError('unreconciled failure was accepted')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
    print('PASS')
