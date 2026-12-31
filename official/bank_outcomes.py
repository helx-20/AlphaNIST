"""Re-use the preregistered 12 comparisons after validating all thirty bank processes."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from bank_review import pick,engine_checks,sig,digest,BASE,MODES,CAPTURE,MODEL,LANES,scheduled,value
from solve_outcomes import analyze,summaries,classify,FAMILY
LOCK='6b450a1fa03cfe27299493160f0a8ccc77f2b3bdcb90dff7eb3944b2ebf938dc'
OUTCOMES='0bf2a6ad19bf8ce65046ed8e2e4571443a906f1ccde81caa97214beeb6c9a4f2'


def run(root,phase):
    assert phase=='formal' and digest(BASE/'solve_outcomes.py')==OUTCOMES
    file=BASE/f'band120{phase}.json'
    ref=json.loads(file.read_bytes())
    assert digest(BASE/'bank_review.py')==LOCK==ref['review']
    assert ref['collector']==CAPTURE and ref['model']==MODEL and ref['phase']==phase
    assert digest(BASE/'bank_probe.py')==CAPTURE
    engine_checks(ref['records'])
    slots=None
    all_rows={}
    nb=5 if phase=='formal' else 1
    def shape(t):
        return np.stack(t).reshape(nb,-1,5,LANES//5).transpose(0,2,1,3).reshape(nb,5,-1)
    for k in MODES:
        parts=[]
        for rep in '12':
            a=k+rep
            rows,meta=pick(root,phase,k,rep,ref['version'])
            assert value(meta)==ref['records'][a]
            assert len(rows)==len(ref['batches'])==scheduled(phase)
            buf=[]
            for t,p in zip(rows,ref['batches'],strict=True):
                assert sig(t['raw'])==p['first'][a] and t['initial']==p['initial'][a]
                assert t['draw']==p['source']['draw'] and t['noise']==p['paired']['digest']
                assert p['paired']['prior_match']==(t['noise']==p['source']['noise'])
                buf.append(classify(t['y'].numpy()[:,1:],t['length'].numpy()))
            parts.append(shape(buf))
            pos=shape([r['slots'].numpy() for r in rows]).astype(np.int64)
            if slots is None:
                slots=pos
            assert np.array_equal(pos,slots)
            del rows
        all_rows[k]=np.stack(parts,-1)
    out=analyze(all_rows,slots,phase)
    for k,v in out['stages'].items():
        panel=ref['panels'][k]
        assert np.array_equal(v['table'],panel['table']) and v['counts'][-1]==panel['flip']
        for i,q in enumerate(panel['by_bank']):
            assert np.array_equal(summaries(all_rows[k][i:i+1])['table'],q['table'])
        for i,q in enumerate(panel['tasks']):
            assert np.array_equal(summaries(all_rows[k][:,i:i+1])['table'],q['table'])
    for k,p in out['pairs'].items():
        assert p['net'][-1]==ref['effect']['_'.join(k)]['flip']['delta']
    return value(dict(phase=phase,source=digest(file),n=slots.size,arms=list(MODES),metrics=list(FAMILY),**out))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
