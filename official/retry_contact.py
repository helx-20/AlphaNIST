"""Descriptive decompositions of original-noise retry and slot-distribution comparisons."""
from pathlib import Path
import json,sys
import numpy as np

import hundred_phase as f

PAIRS={'force':(('M','C'),('MR','CR'),('C','CR'),('M','MR'),('P','C'),('P','CR')),
       'seven':(('D','DR'),('DR','F'),('DR','A'),('F','A')),
       'clock':(('DR','F'),('DR','A'),('F','A')),
       'wide':(('M','V'),('MR','VR'),('V','VR')),
       'lead':(('MR','T8'),('MR','T24'),('T8','T24')),
       'early':(('MR','E'),('P','E')),
       'both':(('MR','E'),('MR','Z'),('E','Z'))}
FILES={'force':'forcePoint','seven':'sevenPoint','clock':'clockPoint','wide':'widePoint','lead':'leadPoint','early':'midwayPoint','both':'midwayBoth'}


def labels(kind,a):
    if kind=='clock':
        import clock_panel as api
        names={c:api.label(tag,a) for c,tag in zip(api.CODES,api.ARMS,strict=True)}
    else:
        if kind=='force':
            import force_panel as api
        elif kind=='seven':
            import seven_panel as api
        elif kind=='wide':
            import wide_panel as api
        elif kind=='lead':
            import lead_panel as api
        else:
            assert kind in ('early','both')
            import midway_panel as api
        names={c:api.at(a,c)[0] for c in api.CODES if kind!='early' or c!='Z'}
    return {m:v for m,v in names.items() if m in set(sum(PAIRS[kind],()))}


def read(root,kind,a):
    name=FILES[kind]+str(a)+'.json'
    from hundred_panel import report
    d=report(name)
    assert d['trials']==102400 and d['at']==a*1000 and tuple(d['tasks'])==tuple(f.TASKS)
    identify=labels(kind,a)
    outcomes={m:[] for m in identify}
    slots=[]
    for i,row in enumerate(d['records']):
        assert row['seed']==f.SEEDS[i]
        index=None
        for m,key in identify.items():
            assert d['training'][key]['sha']==row['models'][key]['sha']
            if kind in ('early','both'):
                from midway_panel import early
                stem=early.evaluation(a,m,row['seed'])
                assert row['files'][key]==stem and row['logs'][key]['gpu']==1
                item=dict(row,models={stem:row['models'][key]})
            else:
                stem=key
                item=row
                assert row['logs'][key]['gpu']==(0,0,1,0,1)[i]
            z,index=f.single(root,item,stem,index)
            outcomes[m].append(z)
        slots.append(index)
    f.check_slots(np.stack(slots))
    cells={m:np.stack(lst) for m,lst in outcomes.items()}
    for m,x in cells.items():
        np.testing.assert_array_equal(f.counts(x)[0],d['totals'][identify[m]]['by_task'])
    changes={v+'_'+u:f.delta(cells[u],cells[v]) for u,v in PAIRS[kind]}
    if kind=='force':
        code=np.eye(6,dtype=int)[[0,1,2,3,3,3,4,5]]
        for u,v in PAIRS[kind]:
            cross=np.asarray(changes[v+'_'+u]['task_tables'])
            np.testing.assert_array_equal(code.T@cross@code,d['reasons']['transfers'][u+'_to_'+v])
    return dict(file=name,sha=f.digest(Path(name)),names=identify,
                counts={m:f.counts(v).tolist() for m,v in cells.items()},
                changes=changes)


def collect(root,kind):
    assert kind in FILES
    ages=range(89,101) if kind=='seven' else range(85,93 if kind in ('wide','force') else 89)
    return dict(method=kind,labels=f.NAMES,tasks=f.TASKS,
                points={str(a):read(root,kind,a) for a in ages})


if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
