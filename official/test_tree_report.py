"""Exercise the full multi-window audit and reject a corrupt parent link."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from tree_report import check, WEIGHTS
from test_tree_split import simulate
from window_report import report as window_report


def test_window_parser(root):
    log=root/'training.log'
    lines=['CONTINUE /example/model_53000.pt next 53001 lr 0.00005']
    lines += [f'RISK_START tree {seed} digest 8192 0.1 0.3' for seed in (66,67)]
    size=8192*3200//5
    raw=[[size,20,18,0,18]]*5
    support=[[[size//2,10,1]]*5]*2
    risk=[dict(steps=size,weighted_steps=size,done=20,failed=2,weighted_failed=2,step_ess=size)]*5
    for tick in range(3200,32001,3200):
        lines.extend([f'FIVE_WINDOW {tick} {raw}',f'RISK_SUPPORT {tick} {support}',
                      f'RISK_WINDOW {tick} {risk}',f'RISK_DRAWS {tick} {[[5*size,10]]*5}'])
    lines+=['SPLIT_FINAL 32000 42 [22, 20]', 'VERIFIED /example/model_54000.pt 32000 32345']
    log.write_text(chr(10).join(lines))
    row=window_report(log,'tree',details=True)
    assert row['splits']==42 and row['all']['failed']==100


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
    info=q['failure_weights']['any']
    assert 0<info['slot_ess']<=info['root_ess']<=info['leaf_ess']<=info['events']
    assert info['roots']==q['failed_lineages'] and info['slots']==q['distinct_failed_slots']
    p=root/'tree-0.pt'
    data=torch.load(p,weights_only=True)
    backup=data['segment_slots'].clone()
    data['segment_slots'][0]=-1
    torch.save(data,p)
    try:
        check(log,prefix,ticks,block)
    except AssertionError:
        pass
    else:
        raise RuntimeError('Corrupt slot accepted')
    data['segment_slots']=backup
    bc=q['branch_causes']
    assert bc['repeat_safety']+bc['repeat_timeout']+bc['with_both_causes']==q['extra_failures_on_same_root']
    ix=torch.where(data['safety'])[0][0]
    data['safety'][ix]=False
    torch.save(data,p)
    try:
        check(log,prefix,ticks,block)
    except AssertionError:
        pass
    else:
        raise RuntimeError('Lost safety flag was accepted')
    data['safety'][ix]=True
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
        test_window_parser(Path(tmp))
        test(Path(tmp))
    print('PASS')
