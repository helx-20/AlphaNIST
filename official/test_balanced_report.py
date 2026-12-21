"""Check exact window closure, censoring and split reconciliation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from balanced_report import pairs, account, within_inspection


def test_ranking():
    t=np.array([0,1,1,0,0,0,0,0])
    ticks=np.array([32,32,32,32,64,64,32,32])
    scores=np.array([.6,.2,.8,.4,.8,.9,.1,.3])
    for frac in (.1,.5):
        idx=within_inspection(frac,t,[6,2],ticks,scores)
        assert np.array_equal(np.where(idx)[0],[0,2,5,7])
    assert within_inspection(1.,t,[6,2],ticks,scores).all()


def test_account():
    # Same 200 steps. A higher failure fraction offsets fewer completions.
    control={'all':dict(steps=200,done=40,failed=8,failed_terminal_appearances=40),
             'tasks':[dict(steps=100,failed=2),dict(steps=100,failed=6)]}
    method={'all':dict(steps=200,done=20,failed=8,weighted_failed=6,weighted_steps=180,
                       failed_terminal_appearances=34),
            'tasks':[dict(steps=50,failed=2),dict(steps=150,failed=6)]}
    audit=dict(weights=dict(branch=dict(steps=80,failed=6),survivor=dict(steps=20,failed=1)),
               all_pairs=dict(src_fail_by_copy_fail=[[4,1],[1,2]]))
    r=account(control,method,audit)
    assert r['raw_difference']==0 and r['failure_draw_difference']==-6
    assert r['per_episode_at_method_volume']==4 and r['volume_at_control_rate']==-4
    assert r['step_mix_at_control_task_rates']==2 and r['within_task_at_method_mix']==-2
    assert r['failed_lineages_counting_siblings_once']==6 and r['raw_minus_weighted_failures']==2
    assert np.isclose(r['weighted_step_difference_at_control_rate'],-.8)
    assert np.isclose(r['weighted_rate_residual'],-1.2)


def test(root):
    totals=np.zeros((10,3,5,3),dtype=np.int64)
    for rank in range(2):
        events=[]
        codes=[]
        for i in range(10):
            t=3168+3200*i
            task=(rank+i)%5
            age=345 if i==2 else 20
            events.append([t,task,age,30,50,.47,.02,.01])
            record=[]
            durations={0:(5,4,16),1:(5,15,16),2:(5,5,16),3:(10,20,16)}.get(i,(32,33,16))
            for j,duration in enumerate(durations):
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
    assert r['weights']['branch']['steps']==2*((5+4)+(5+15)+(5+5)+(10+20)+5*65+64)
    assert r['weights']['branch']['failed']==30
    assert r['near_failure']['sources_with_full_followup']==18
    near=r['near_failure']
    assert near[5]['within']['sources']==6 and near[5]['within']['copy_failed_by_k']==4
    assert near[5]['before_horizon']['sources']==4 and near[5]['horizon']['sources']==2
    assert near[5]['exact']['copy_failed_before_horizon']==2
    assert near[10]['exact']['sources']==2 and near[10]['exact']['copy_failed']==0
    assert near[10]['not_failed_by_k']['copy_failed']==6
    assert near[20]['exact']==dict(sources=0)
    profile=r['score_profile']['1.0']
    assert profile['events']==18 and profile['failures_at_horizon']==2
    assert profile['near'][5]==dict(failed=6,before_horizon=4)
    assert r['score_profile']['0.1']==profile  # one event per test group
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
    test_ranking()
    test_account()
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
    print('PASS')
