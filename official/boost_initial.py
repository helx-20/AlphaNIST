"""Align first stochastic draws before the optimizer. No changes to any training operation."""
from hashlib import sha256
from pathlib import Path
import json,os,sys
from restart_initial import checked
from boost_constants import DATASET,ACTOR,DIGEST,PREVIOUS
TAGS=('boostback',)


def baseline(path):
    a=[]
    for item,sha in PREVIOUS.items():
        body=(path/(item+'GrowplainS80U4000.json')).read_bytes()
        assert sha256(body).hexdigest()==sha
        d=json.loads(body)
        assert d['stem']==item+'GrowplainS80U4000' and d['solver_faults']==0
        assert d['entropy_on']==4000 and d['entropy_off']==0 and d['parent']==ACTOR
        assert d['reference']['dataset']=={'Backdeep':'deepbag','Backmild':'mildbag','Forceback':'forcebag'}[item]
        assert d['reference']['recovery']==item.lower()
        assert [v['seed'] for v in d['actions']]==[80,81]
        a.append([(r['before'][0],r['after'][0]) for r in d['actions']])
    assert a[0]==a[1]==a[2]
    return a[0]


def pilot(path,tag):
    name=tag.capitalize()+'GrowplainS80U36'
    d=json.loads((path/(name+'.json')).read_bytes())
    assert d['reference']['dataset']==DATASET and d['reference']['copies']==DIGEST and d['parent']==ACTOR
    assert d['reference'].get('recovery')==('boostback' if tag=='boostback' else None)
    assert d['stem']==name and d['entropy_on']==36 and not d['entropy_off'] and not d['solver_faults']
    assert [v['seed'] for v in d['actions']]==[80,81]
    return d


def trials(path,tag,n):
    assert tag in TAGS and n in (36,4000)
    ref=baseline(path)
    test=[]
    if n==4000:
        test.append(pilot(path,tag))
    out={}
    for j,(b,a) in enumerate(ref):
        action=None
        for item in test:
            assert item['initial']==test[0]['initial']
            u=item['actions'][j]
            assert (b,a)==(u['before'][0],u['after'][0])
            assert action is None or u['actions'][0]==action
            action=u['actions'][0]
        out[j+80]=(b,a,action)
    return out


def main():
    pin=Path(os.environ['A'])
    place=Path(sys.argv.pop(1))
    tag=sys.argv.pop(1)
    n=int(os.environ['NIST_SEARCH_UPDATES'])
    ref=trials(place,tag,n)
    script=pin/'train.py'
    sys.argv[0]=str(script)
    sys.path[0]=str(pin)
    import run_event
    assert Path(run_event.__file__).resolve()==(pin/'run_event.py').resolve()
    run_event.event=checked(run_event.event,ref)
    namespace=vars(sys.modules['__main__'])
    namespace.update(__file__=str(script),__cached__=None)
    exec(compile(script.read_bytes(),str(script),'exec'),namespace)


if __name__=='__main__':
    main()
