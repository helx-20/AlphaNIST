"""Derive and evaluate one deployable stopping policy on already audited fork records."""
from pathlib import Path
import json,sys
import torch
from cut_report import Cut,audit,TRIAL,evidence,SLOT,CODE
from stop_extract import observations,concatenate
from stop_stats import evaluate,FIT,TEST


def check(x,mode,pilot):
    assert x['mode']==mode and x['version']==CODE and x['decision']==TRIAL and x['actual']==SLOT
    assert mode in ('pilot','formal')
    assert (x['source'],x['early'])==('new8',8)
    assert x['backward']=='highest' and x['trial']==pilot
    n,start=(4,20910) if mode=='pilot' else (FIT+TEST,20100)
    assert x['count']==n and len(x['records'])==2*n
    assert [(r['index'],r['rank']) for r in x['records']]==[(k,h) for k in range(start,start+n) for h in (0,1)]


class Decision(Cut):
    def __init__(self,work,mode,ledger):
        super().__init__(work,mode,ledger.get('ten_transport','-'),ledger.get('ten_report','-'))
        self.current=[]
        self.ledger=ledger

    def add(self,r,z,j,summary):
        super().add(r,z,j,summary)
        self.current.append(observations(z,j,self.edge[-1]))

    def finish(self,result):
        repeated=super().finish(result)
        assert self.ledger==json.loads(json.dumps(repeated,allow_nan=False))
        return concatenate(self.current,repeated)


def main(jobs,root,work,mode,sig,prior):
    assert mode in ('pilot','formal') and (mode=='pilot')==(prior=='-')
    base=evidence(work/('cut80'+mode+'.json'),sig)
    if mode=='formal':
        check(evidence(work/'cut80pilot.json',prior),'pilot',None)
    check(base,mode,None if mode=='pilot' else prior)
    state=Decision(work,mode,base)
    inputs=audit(jobs,root,work,mode,TRIAL,transport=state)
    tally={k:dict(n=len(z['x']),live=z['alive'].sum(0).tolist(),saved=z['s'].sum(0).tolist())
           for k,z in inputs.items()}
    out=dict(source=sig,code=CODE,table=SLOT,mode=mode,trial=base['trial'],tally=tally)
    if mode=='formal':
        out.update(fit=[20100,20195],test=[20196,20387],**evaluate(base,inputs))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(*map(Path,sys.argv[1:4]),*sys.argv[4:]),indent=1,allow_nan=False))
