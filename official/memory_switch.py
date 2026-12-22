"""Conditional shared-uniform overlap for two delayed history samplers."""
from pathlib import Path
import json
import sys

import numpy as np

from memory_replay import REPORTS, SPAN, STARTS, group, proposal
from prior_factorial import coupled_switch, issue_draws
from state_risk import digest, load


def worker(name,trace,ref,data):
    log=data['draw_summary']
    cells=data['slots']['cells'].numpy().astype(int)
    assert trace['seed']==ref['seed']==data['seed'] and trace['record']==ref['record']
    order=np.argsort(cells%5,kind='stable')
    counts=np.diff(log['limits'])
    assert np.array_equal(STARTS,log['boundaries'])
    assert counts.tolist()==[r['starts'] for r in ref['history']]
    u,original,first=issue_draws(log,order,counts)
    j=0 if name=='history' else 1
    end,_,slot,length,result,_,_=log['rows'].numpy().T
    start=end-length
    history=[np.zeros((len(cells),3)) for _ in range(2)]
    values=[]
    for i,stats in enumerate(trace['series'],1):
        assert stats['first']==STARTS[i]
        keep=(start>=(i-1)*SPAN)&(start<i*SPAN)
        assert np.all(end[keep]<STARTS[i])
        added=group(slot[keep],length[keep],result[keep],len(cells))
        for h,half in zip(history,[300,900],strict=True):
            h*=2**(-50/half)
            h+=added
        a,b=[proposal(cells,h)[order] for h in history]
        logged=log['laws'][i].numpy()[order]
        np.testing.assert_allclose([a,b][j],logged,rtol=1e-12,atol=1e-15)
        tv=.5*abs(a-b).sum()
        assert abs(tv-stats['tv'])<1e-12
        expected=coupled_switch(a,b)
        assert tv<=expected+1e-12
        left,right=log['limits'][i:i+2]
        def sample(q):
            cdf=q.cumsum()
            cdf[-1]=1.
            return order[np.searchsorted(cdf,u[left:right],side='right')]
        left_draws,right_draws=sample(a),sample(b)
        np.testing.assert_array_equal([left_draws,right_draws][j],original[left:right])
        np.testing.assert_array_equal(cells[left_draws]%5,cells[right_draws]%5)
        values.append(dict(n=right-left,tv=float(tv),expected=expected,
                           changed=int((left_draws!=right_draws).sum()),
                           type_changed=int((cells[left_draws]!=cells[right_draws]).sum())))
    assert sum(r['n'] for r in values)==len(u)-first
    return dict(seed=ref['seed'],samples=values)


def summarize(rows):
    count=sum(r['n'] for r in rows)
    return dict(n=count,windows=len(rows),tv=float(np.mean([r['tv'] for r in rows])),
                expected_by_window=float(np.mean([r['expected'] for r in rows])),
                expected_by_draw=sum(r['n']*r['expected'] for r in rows)/count,
                changed=sum(r['changed'] for r in rows),type_changed=sum(r['type_changed'] for r in rows))


def run(root):
    path=Path('memoryReplay53.json')
    assert digest(path)=='9077bafc24b6b6bf8b3fc974ebe14bb83155bfe819a7779ea6722a32549ebaa8'
    replay=json.loads(path.read_text())
    arms={}
    for name,(key,stamp) in REPORTS.items():
        report=Path(key+'.json')
        assert digest(report)==stamp==replay[name]['input']
        raw=json.loads(report.read_text())
        ranks=[]
        for tag in ['m1','m2']:
            train=raw['training'][tag]
            for record in train['ranks']:
                file=root/'target20'/'search'/train['stem']/f"control-{record['seed']}.pt"
                assert digest(file)==record['record']
                trace=replay[name]['ranks'][len(ranks)]
                ranks.append(worker(name,trace,record,load(file)))
        arms[name]=dict(ranks=ranks,**summarize([x for r in ranks for x in r['samples']]))
    allrows=[x for arm in arms.values() for r in arm['ranks'] for x in r['samples']]
    return dict(source=digest(path),arms=arms,total=summarize(allrows))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
