"""Exercise the full multi-window audit and reject a corrupt parent link."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from tree_report import check, WEIGHTS
from test_tree_split import simulate


def test(root):
    ticks=640
    block=320
    prefix=root/'tree'
    log=root/'observed.log'
    ranks=[simulate(prefix,i,4096,ticks,block) for i in range(2)]
    copies=[r[0] for r in ranks]
    buckets=np.array([r[1] for r in ranks]).sum(0)
    lines=['TREE_START 66','TREE_START 67',f'SPLIT_FINAL {ticks} {sum(copies)} {copies}']
    for i,b in enumerate(buckets):
        end=(i+1)*block
        risk=[]
        for v in b.transpose(1,0,2):
            s,d,f=map(int,v.sum(0))
            w=np.array(WEIGHTS)
            ws,wd,wf=(w@v).tolist()
            risk.append(dict(steps=s,done=d,failed=f,weighted_steps=ws,weighted_failed=wf,
                             step_ess=float(ws**2/((w*w)@v[:,0]))))
        lines.append(f'RISK_WINDOW {end} {risk}')
        lines.append(f'TREE_BUCKETS {end} {b.tolist()}')
    log.write_text(chr(10).join(lines))
    report=check(log,prefix,ticks,block)
    q=report['counts']
    assert q['repeat_events']>0 and all(v>0 for v in q['actual_fan'].values())
    assert q['failed_lineages']==report['weights']['all']['failed']-q['extra_failures_on_same_root']
    assert report['weights']['all']['steps']==8192*ticks
    p=root/'tree-0.pt'
    data=torch.load(p,weights_only=True)
    ix=torch.where(data['rows'][:,4]>0)[0][0]
    data['rows'][ix,4]=0
    torch.save(data,p)
    try:
        check(log,prefix,ticks,block)
    except AssertionError:
        return
    raise RuntimeError('Lost parent link was accepted')


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
    print('PASS')
