"""Close the loop from a synthetic forest to the independently computed joint moments."""
import numpy as np
import torch
from pathlib import Path
from tempfile import TemporaryDirectory
from test_tree_split import simulate
from tree_report import rank_check
from window_report import report
from draw_report import summarize
from joint_report import at_cut
from fresh_joint import analyze,design


def test_mass(d):
    n=500
    ratios=torch.where(torch.arange(n)%3==0,.5,1.125)
    simulate(d/'tree',0,n,1280,period=8,ratios=ratios)
    path=d/'tree-0.pt'
    _,stats=rank_check(path,0,1280,period=8,ratios=np.ones(n))
    assert stats['joint']['cuts']>0
    assert stats['joint']['failure_weights']==stats['causes']['failure_weights']
    _,stats=rank_check(path,0,1280,period=8,ratios=ratios.numpy())
    joint=stats['joint']
    obj=torch.load(path,map_location='cpu',weights_only=True)
    v=obj['slot_totals']['counts'][1]
    x=obj['rows'].double()
    end=obj['end']
    w=x[:,3]*ratios[obj['segment_slots'].long()]
    lengths=torch.where(end>0,end//2,torch.where(end<0,-end,1280))-x[:,0]
    assert sum(joint['steps_by_task'])==(lengths@w+v[:,0].double()@ratios.double())
    assert sum(joint['squares_by_task'])==lengths@w.square()+v[:,0].double()@ratios.double().square()
    assert joint['failure_weights']['safety']['mass']==w[obj['safety']].sum()+v[:,3].double()@ratios.double()
    assert 0<joint['cuts']<stats['copies']
    assert sum(joint['failures_by_task'])==joint['failure_weights']['any']['mass']
    try:
        rank_check(path,0,1280)
    except AssertionError:
        pass
    else:
        raise AssertionError('Incorrect inspection interval accepted')


def test_logs(log):
    lines=['CONTINUE /example/model_53000.pt next 53001 lr 0.00005']
    lines += [f'RISK_START tree {s} digest 8192 0.1 0.3' for s in (66,67)]
    n=8192*3200//5
    raw=[[n,200,180,20,180]]*5
    risk=[dict(steps=n,weighted_steps=n,done=200,failed=20,weighted_failed=20,step_ess=n)]*5
    for i in range(1,2001):
        t=i*32
        lines.append(f'AUDIT {t} {[0,i*10,0,i*9,0]} lr 0.1')
        if i%100==0:
            lines.extend([f'FIVE_WINDOW {t} {raw}',f'RISK_WINDOW {t} {risk}',
                          f'RISK_SUPPORT {t} {[[[n//2,100,10]]*5]*2}',
                          f'RISK_DRAWS {t} {[[5*n,100]]*5}',f'RISK_TRACE {t} {[[1,5,1,1]]*100}'])
        if i%1000==0:
            lines.append(f'JOINT_COUNTS {t} {[i,i]} {[i//2,i//2]}')
            if i==2000:
                lines.append('SPLIT_FINAL 64000 4000 [2000, 2000]')
            lines.append(f'VERIFIED /example/model_{53000+i}.pt {t} {t+350}')
    log.write_text(chr(10).join(lines))
    for i in (1000,2000):
        lines,view=at_cut(log,i*32)
        row=report(view,'tree',details=True,joint_updates=i)
        d=summarize(view,row,'tree',updates=i)
        assert row['splits']==2*i and len(row['windows'])==i//100
        assert row['all']['steps']==i*8192*32 and d['unique_terminals']==i


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        test_mass(Path(tmp))
        test_logs(Path(tmp)/'train')
    assert [x[0]['run_seed'] for x in design(dict(seed=512500))]==[712500,912500,1012500,1112500]
    assert analyze([[.1],[.2],[.3],[.4]])['mean_pp']==[.25]
    from roulette_balance import compare_pairs,summary
    order=torch.arange(20)
    tags=np.repeat(np.arange(5),4)
    x=dict(mode='combo',pairs=order.reshape(-1,2),issued=order.clone(),wanted=order<19,
           p=torch.ones(20),q=torch.ones(20))
    v=compare_pairs(x,tags,np.tile([0.,1.,1.,0.],5))
    z=summary([v])
    assert z['all']['pairs']==9 and z['by_task'][0]['difference_pp']==0
    assert z['by_task'][4]['signed_sum_over_rms']==-1.
    x['q'][0]=2.
    try:
        compare_pairs(x,tags,np.tile([0.,1.,1.,0.],5))
    except AssertionError:
        pass
    else:
        raise AssertionError('An unmatched pair passed')
    print('PASS')
