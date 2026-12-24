"""Separate exploratory branch, conditional on the first locked endpoint failing its own rule."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from replica_choice import check,CONTROL,family
from replica_build import SEED_PAIRS,SMOKE
from replica_metric import evidence,label

CHOICE='f109a536b001c5796775afb68a686110d3eb89a641016f448712704023bf8ec5'
CURVE='629c6e71b1353746d4c9daf6e249e20d31fccecf769c0b1f5fdad0f29b5fd258'
FIRST=SEED_PAIRS[0]
CANDIDATE='histplain'
SELECTED='flowplain'


def verified(path,digest):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==digest
    return json.loads(raw)


def rationale(folder):
    choice=verified(folder/'replicaChoice63.json',CHOICE)
    curve=verified(folder/'catalogBand63.json',CURVE)
    assert check(choice)==curve['selected']==SELECTED
    assert curve['locked']==CHOICE and curve['control']==CONTROL and curve['ages']==list(range(55,60))
    levels={m:[v['net'] for v in row['levels']] for m,row in curve['rows'].items()}
    assert len(levels)==7 and all(len(x)==5 for x in levels.values())
    assert [m for m,v in levels.items() if min(v)>0]==[CANDIDATE]
    assert levels[CANDIDATE]==[33,164,100,41,23]
    assert choice['scores'][CANDIDATE]-choice['scores'][CONTROL]==levels[CANDIDATE][-1]
    return levels[CANDIDATE]


def check_result(report,summary):
    assert report['choice']==CHOICE and report['round']==1 and report['seeds']==list(FIRST)
    assert report['selected']==SELECTED and report['control']==CONTROL
    assert report['passed'] is False and report['effect']==summary and summary['passed'] is False
    assert len(summary['pairs'])==2
    passed=all(x['net']>0 for x in summary['pairs']) and summary['ci']['macro']['interval'][0]>0
    assert not passed


def verify_result(folder,report_sha):
    levels=rationale(folder)
    file=folder/'replicaRound1.json'
    d=verified(file,report_sha)
    labels=[label(m,s,59000) for s in FIRST for m in (CONTROL,SELECTED)]
    proof=evidence(file.with_suffix('.npz'),d,FIRST,labels)
    check_result(d,proof)
    return dict(exploratory=True,choice=CHOICE,curve=CURVE,screen=levels,endpoint=report_sha,
                proof=d['proof'],failed_rule=True,candidate=CANDIDATE,comparators=[CONTROL,SELECTED],
                seeds=list(FIRST),ages=[57000,58000,59000],parent=d['parent'],manifest=d['manifest'],
                models={k:d['training'][k]['sha'] for k in labels})


def scope(method,seed,n):
    assert method==CANDIDATE and family(method)=='history'
    assert (seed==SMOKE and n==36) or (seed in FIRST and n==5000)


def allowed(folder,stamp,method,seed,n):
    scope(method,seed,n)
    spec=verified(folder/'exploreCondition63.json',stamp)
    assert spec==verify_result(folder,spec['endpoint'])
    return family(method)


if __name__=='__main__':
    folder=Path('.')
    if sys.argv[1]=='record':
        assert len(sys.argv)==3
        print(json.dumps(verify_result(folder,sys.argv[2]),allow_nan=False,indent=2))
    else:
        assert sys.argv[1]=='check' and len(sys.argv)==6
        print(allowed(folder,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
