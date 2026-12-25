"""Fit only on the training partition until the diagnostic has been bound."""
from pathlib import Path
import sys,json
import torch
from refit_head import OLD,SOURCES,CUTOFF
from refit_panels import sources,sha
from refit_fit import deliver
from fork_axis_fit import fit,collect,SCALES,HOLD,LOG
from fork_axis_hold import table,retained


def run(jobs,root,mode):
    assert mode in ('check','final')
    old,docs=sources(root)
    data=collect(jobs,old,docs)
    trial=fit(data,root,False)
    same={k:old[k] for k in ('actor','nets','law','risk','pin')}
    spec=dict(**same,version=1,old=OLD,source=list(SOURCES),cutoff=list(CUTOFF),
              original_hold=HOLD,original_log=LOG,label='signed_suffix',scales=list(SCALES))
    out=root/'axisHold76.json'
    print('fit',trial[2]['prices'],trial[2]['n'],flush=True)
    if mode=='check':
        checked=table(retained(jobs,docs,old,trial))
        deliver(dict(spec,partial=trial[2],**checked),out)
        return
    d=json.loads(out.read_bytes())
    assert d['partial']==trial[2] and all(d[k]==v for k,v in spec.items())
    raw,scaled,record=fit(data,root,True)
    metadata=dict(spec,full=record,hold=sha(out))
    obj=dict(metadata,params=scaled)
    path=root/'axisHead76.pt'
    if not path.exists():
        with path.open('xb') as f:
            torch.save(obj,f)
    item=torch.load(path,map_location='cpu',weights_only=True)
    assert item.keys()==obj.keys() and all(item[k]==v for k,v in metadata.items())
    assert item['params'].keys()==scaled.keys()
    assert all(torch.equal(v,item['params'][k]) for k,v in scaled.items())
    deliver(dict(metadata,model=sha(path)),root/'axisLog76.json')
    print(sha(path),record['prices'])


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),Path.cwd(),sys.argv[2])
