"""Check intensity schedules on the same recorded histories, before running them."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from memory_replay import group
from online_starts import propose,SPAN,HALF,CAP
from reset_schedule import record,fraction
from risk_bands import reference
from search_trial import Trial
from state_risk import digest,load


ARMS=('bandfront','bandback','bandlight','bandheavy')


def run(root):
    torch.set_num_threads(1)
    trial=Trial('bandtotal',66,1000)
    folder=root/'transport50'/'review'
    src=folder/(trial.stem+'.json')
    doc=json.loads((Path(__file__).parent/'develop9.json').read_bytes())
    assert doc['training']['bandtotal']['training']==digest(src)
    streams=[]
    laws={m:[] for m in ARMS}
    for seed,rank in zip(trial.seeds,json.loads(src.read_bytes())['ranks'],strict=True):
        path=trial.folder(folder/'bandSlots53'/'target20')/f'control-{seed}.pt'
        assert digest(path)==rank['record'] and rank['seed']==seed
        x=load(path)
        assert x['bank']==rank['bank'] and x['ticks']==32000
        cells=x['slots']['cells']
        d=x['draw_summary']
        info=d['band_info']
        a=d['laws']
        bounds=[0,*range(SPAN+CAP,32002,SPAN)]
        assert d['boundaries']==bounds and list(a.shape)==[20,len(cells)]
        end,_,slot,length,result,_,_=d['rows'].numpy().T
        start=end-length
        assert length.sum()==32000*4096
        index=np.searchsorted(bounds,start,side='right')-1
        count=np.bincount(index,minlength=20)
        assert np.array_equal(count.cumsum(),d['limits'][1:])
        p=a[0]
        hist=np.zeros((len(p),3))
        rows={m:[] for m in ARMS}
        for j,boundary in enumerate(bounds):
            if j:
                train=(start>=(j-1)*SPAN)&(start<j*SPAN)
                assert end[train].max()<boundary
                hist*=2**(-SPAN/HALF)
                hist+=group(slot[train],length[train],result[train],len(p))
            for m in ARMS:
                alpha=fraction(m,j)
                q=propose(cells,torch.from_numpy(hist),m,info,refresh=j) if j else p
                torch.testing.assert_close(q,p+2*alpha*(a[j]-p),rtol=1.e-12,atol=1.e-15)
                if j:
                    alt=reference(cells.numpy(),hist,m,info,refresh=j)
                    np.testing.assert_allclose(q.numpy(),alt,rtol=1.e-12,atol=1.e-15)
                assert (q>=(1.-alpha)*p).all()
                rows[m].append(dict(first=boundary,starts=int(count[j]),mix=alpha,tv=float((q-p).abs().sum()*.5)))
        for m in ARMS:
            laws[m].append(dict(seed=seed,history=rows[m]))
        streams.append(dict(seed=seed,source=rank['record'],starts=len(slot)))
    return dict(diagnostic_only=True,original=trial.name,training=digest(src),streams=streams,
                summary={m:record(m,r) for m,r in laws.items()},tables=laws)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
