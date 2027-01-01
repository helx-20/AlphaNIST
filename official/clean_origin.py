"""Same 84k weights under earlier and clean evaluations. Mask edits are reported separately."""
from pathlib import Path
import json,sys
import numpy as np
from clean_panel import panel,parse,CERT,TASKS,SEEDS,KEYS,digest
from clean_pair import classes
from clean_review import BASE


def origin(root):
    folder=root/'clean132/origin84'
    cert=root/'screen130/v1'
    p=panel(folder,cert/'screen130.json',BASE,1.)
    screen=json.loads((cert/'screen130.json').read_bytes())
    ref=Path(__file__).parent/'wpickPoint85.json'
    report=json.loads(ref.read_bytes())
    assert report['trials']==102400 and report['slots']==37530
    assert [r['seed'] for r in report['records']]==list(SEEDS[1:])
    changes=[]
    tasks=np.zeros((5,4,4),dtype=np.int64)
    baselines=[]
    for k,b in enumerate(report['records'],1):
        s=b['seed']
        before=root/'fiveBanks'/str(s)/'s84plain84.json'
        after=folder/f'{s}.json'
        raw=json.loads(before.read_bytes())
        oth=json.loads(after.read_bytes())
        row,ids,f=parse(after,screen,k,BASE,1.)
        assert digest(before)==b['models']['s84plain84']['record']
        assert row==p['rows'][k-1] and raw['bank']==oth['bank']==b['bank']
        assert (raw['quick_per_task'],raw['horizon_steps'])==(4096,375) and len(raw['trials'])==8
        for j,(x,y) in enumerate(zip(raw['trials'],oth['trials'],strict=True)):
            assert x['sha']==y['sha']==BASE and x['seed']==y['seed']==s+j
            assert x['flags']==y['flags'] and x['lane']==y['lane'] and x['task']==y['task']
            assert x['initial']==b['initial'][j] and x['names']==y['names']
            assert x['factor']==y['factor']==.9 and x['excluded']==y['excluded']==0
        legacy=np.asarray([x['slots'] for x in raw['trials']])
        dropped=np.fromfile(cert/f'mask{k}.bin',dtype=np.uint8).astype(bool)
        assert legacy.shape==ids.shape==(8,2560) and dropped.shape==(8192,)
        assert legacy.min()>=0 and legacy.max()<8192
        assert digest(cert/f'mask{k}.bin')==screen['rows'][k]['mask']
        assert np.array_equal(dropped[legacy],legacy!=ids) and not dropped[ids].any()
        moved=(legacy!=ids)
        first=np.asarray([x['initial']!=y['initial'] for x,y in zip(raw['trials'],oth['trials'])])
        assert np.array_equal(first,moved.any(1))
        a=classes(np.asarray([x['outcome'] for x in raw['trials']]).reshape(-1,5))
        b2=classes(f)
        def matrix(ix):return np.bincount(a[ix]*4+b2[ix],minlength=16).reshape(4,4)
        task=np.tile(np.repeat(np.arange(5),512),8)
        tasks+=np.stack([matrix(task==i) for i in range(5)])
        changes.append(dict(seed=s,legacy=digest(before),changed_batches=int(first.sum()),
                            all=matrix(slice(None)).tolist(),replacement=matrix(moved.ravel()).tolist(),
                            untouched=matrix(np.repeat(~first,2560)).tolist()))
        baselines.append(legacy)
    def metric(m):
        old=int(m[0].sum())
        new=int(m[:,0].sum())
        return dict(count=int(m.sum()),old=old,new=new,gain=new-old,saved=new-int(m[0,0]),
                    lost=old-int(m[0,0]),common_failure=int(m[1:,1:].sum()),transition=m.tolist())
    tab=tasks.sum(0)
    assert sum(len(np.unique(a)) for a in baselines)==37530
    assert np.array_equal(tab,np.sum([x['all'] for x in changes],axis=0))
    assert int(tab[:,0].sum())==p['counts'][1]
    edits=np.sum([z['replacement'] for z in changes],axis=0)
    same=np.sum([z['untouched'] for z in changes],axis=0)
    p['previous']=dict(source=digest(ref),classes=['success','force','other_safety','timeout'],
                       banks=changes,all=metric(tab),by_task=[metric(x) for x in tasks],
                       replaced=metric(edits),other=metric(tab-edits),identical_batches=metric(same))
    return p


if __name__=='__main__':
    print(json.dumps(origin(Path(sys.argv[1])),allow_nan=False,indent=2))
