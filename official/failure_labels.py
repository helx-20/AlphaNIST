"""Count positive decision labels by failure cause from audited rollout metadata."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def run(prefix):
    meta=json.loads(prefix.with_suffix('.json').read_text())
    tasks=list(meta['counts'])
    assert meta['count_fields']==['episodes','failed_episodes','steps','failed_steps']
    rows=[]
    for i,record in enumerate(meta['records']):
        if i in (1,2):
            assert record['folder'].endswith(('-valid','-diag'))
            continue
        assert record['folder'].endswith('-train') and record['excluded']==0
        folder=prefix.with_name(record['folder'])
        index=json.loads((folder/'index.json').read_text())
        assert index['bank']==meta['banks'][i]==hashlib.sha256((folder/'bank.pt').read_bytes()).hexdigest()
        assert index['info']['tasks']==tasks and index['horizon_steps']==375
        assert [r['seed'] for r in index['trials']]==record['seeds']
        assert sum(len(r['length']) for r in index['trials'])==record['episodes']
        for r in index['trials']:
            assert not r['excluded'] and r['sha']==meta['sha'] and r['factor']==.9
            assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
            task=np.array([tasks.index(r['names'][k]) for k in r['task']])
            flags=np.asarray(r['outcome'],dtype=bool)
            length=np.array(r['length'])
            safety=flags[:,:3].any(1)
            timeout=~safety & ~flags[:,3]
            assert (flags[timeout,4]).all() and (length[timeout]==375).all()
            rows.append(np.stack((task,length,safety,timeout)))
    task,length,safety,timeout=np.concatenate(rows,axis=1)
    safety=safety.astype(bool)
    timeout=timeout.astype(bool)
    def summarize(use):
        failed=(safety | timeout) & use
        n=int(failed.sum())
        pos=int(length[failed].sum())
        def part(mask):
            v=length[mask & use]
            return dict(episodes=len(v),positive_steps=int(v.sum()),episode_share=len(v)/n,
                        label_share=int(v.sum())/pos,median_length=float(np.median(v)),
                        final_5=int(np.minimum(v,5).sum()),final_10=int(np.minimum(v,10).sum()),
                        final_20=int(np.minimum(v,20).sum()))
        return dict(counts=[int(use.sum()),n,int(length[use].sum()),pos],
                    safety=part(safety),timeout=part(timeout))
    by_task={k:summarize(task==i) for i,k in enumerate(tasks)}
    assert {k:v['counts'] for k,v in by_task.items()}==meta['counts']
    return dict(policy=meta['sha'],overall=summarize(np.ones_like(task,dtype=bool)),tasks=by_task)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
