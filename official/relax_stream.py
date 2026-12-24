"""Reconstruct the C/D common reset prefix from both on-disk training streams."""
import json
from pathlib import Path
import sys
import torch
from finish_audit import sequence
from finish_lock import spec as baseline_spec
from finish_state import doc as baseline_doc,TRAIN as STANDARD
from finish_stream import first_actions
from relax_evidence import check
from relax_lock import TRIALS,SEEDS,reference,spec,source
from relax_verify import TRAIN
from state_risk import load,digest
from target_training import fingerprint


def common(left,right):
    a,b=left
    u,v=right
    assert a.ndim==b.ndim==u.ndim==v.ndim==1
    assert a.shape==b.shape and u.shape==v.shape
    n=min(len(a),len(u))
    assert n>=4096 and torch.equal(a[:n],u[:n]) and torch.equal(b[:n],v[:n])
    return dict(lengths=[len(a),len(u)],common=n,uniform=fingerprint([a[:n]]),slots=fingerprint([b[:n]]))


def run(root,key,n):
    from relaxed_state import doc
    assert key in TRIALS
    names=(reference(key),key)
    audits={}
    records=[]
    metadata=[]
    for name,get,define,train in zip(names,(baseline_doc,doc),(baseline_spec,spec),(STANDARD,TRAIN),strict=True):
        meta,stamp=get()
        entry=meta[name]
        stem,arm=define(name,n)
        path=Path(stem+'.json')
        a=json.loads(path.read_bytes())
        assert a['code']==train and (a['method'],a['stem'],a['updates'])==(name,stem,n)
        assert a['arm']==arm=='tree' and a['entropy']==0 and not a['solver_faults']
        assert a['seeds']==list(SEEDS) and a['log']==digest(path.with_suffix('.log'))
        assert a['anchors']==stamp and a['source']==entry['source']==source(key)
        assert a['table']==entry['table'] and a['ratio']==entry['ratio']
        assert a['start']==entry['actor'] and a['risk']==entry['risk'] and a['classifier']==entry['model']
        assert a['initial_lr']==entry['lr'] and len(a['first_score'])==2
        audits[name]=digest(path)
        records.append(a)
        metadata.append(entry)
    c,d=records
    check(d)
    assert 'loss_rule' not in c and metadata[0]==metadata[1]
    for field in ('first','initial','anchors','ratio','table','start','risk','classifier'):
        assert c[field]==d[field]
    results=[]
    for j,s in enumerate(SEEDS):
        tapes=[]
        for item in records:
            rank=item['ranks'][j]
            assert rank['seed']==s and rank['initial']==item['initial'][j]
            path=root/'target20'/'search'/item['stem']/f'tree-{s}.pt'
            assert digest(path)==rank['record']
            raw=load(path)
            u,ids,first=sequence(raw,raw['p'],raw['q'],s,metadata[0])
            assert first==item['first'][j] and rank['stream']==first[0] and rank['batch0']==first[1]
            tapes.append((u,ids))
            del raw
        result=common(*tapes)
        result.update(seed=s,actions=first_actions(c['actions'][j],d['actions'][j]),
                      score8=c['first_score'][j]==d['first_score'][j])
        results.append(result)
        del tapes
    return dict(source=source(key),order=list(names),updates=n,anchors=c['anchors'],audits=audits,ranks=results)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
