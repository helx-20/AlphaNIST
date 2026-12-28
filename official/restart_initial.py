"""Read-only first action check for the remaining data-only comparisons.
Reject a different starting stream before the very first optimizer step.
"""
from hashlib import sha256
import os
from pathlib import Path
import sys
import json

TASKS={'holdfour':80,'stepwise':80,'stayfresh':82,'lateback':82,'stopback':82,'stayback':82}
REFERENCE={80:('Backdeep','2adfdd64125700f712713fe628e1a0eceb86cfa4b7dacfc5e4298e167dd93551'),
           82:('Search','25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc')}


def trials(path,arm,n):
    s=TASKS[arm]
    assert n in (36,4000)
    tag,h=REFERENCE[s]
    raw=(path/f'{tag}GrowplainS{s}U4000.json').read_bytes()
    assert sha256(raw).hexdigest()==h
    a=json.loads(raw)
    assert a['solver_faults']==0 and a['entropy_on']==4000
    action=a if s==80 else None
    if n==4000:
        pilot=json.loads((path/f'{arm.capitalize()}GrowplainS{s}U36.json').read_bytes())
        assert pilot['solver_faults']==0 and pilot['entropy_on']==36
        if s==80:
            assert pilot['parent']==a['parent'] and pilot['initial']==a['initial']
        action=pilot
    out={}
    for j,row in enumerate(a['actions']):
        seed=row['seed']
        assert seed==s+j
        signature=(row['before'][0],row['after'][0])
        first=None
        if action is not None:
            z=action['actions'][j]
            assert seed==z['seed'] and signature==(z['before'][0],z['after'][0])
            first=z['actions'][0]
            if s==80:
                assert first==row['actions'][0]
        out[seed]=(*signature,first)
    assert list(out)==[s,s+1]
    return out


def checked(emit,ref):
    progress=[]
    def wrapped(*v,**kwargs):
        emit(*v,**kwargs)
        if v[0]=='GROW_ACTION':
            _,s,t,b,a,x=v
            assert s in ref and t==len(progress)<32
            progress.append((s,b,a,x))
        if v[0]=='GROW_BEFORE_UPDATE':
            _,s,_=v
            assert len(progress)==32 and all(i[0]==s for i in progress)
            _,b,a,x=progress[0]
            rb,ra,rx=ref[s]
            if (b,a)!=(rb,ra) or (rx is not None and x!=rx):
                emit('RESTART_INITIAL_MISMATCH',s,int(b==rb),int(a==ra),int(rx is None or x==rx))
                raise RuntimeError('First draw does not match the designated record before optimizer')
            emit('RESTART_INITIAL_OK',s,32)
    return wrapped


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
