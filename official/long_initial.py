"""Check the first CUDA draw before any optimizer step, record all 32 draws for later comparisons."""
import json,os,sys
from pathlib import Path
from restart_initial import checked
from long_parent import ARMS,phase


def trials(root,tag,k,n):
    s=phase(k)['first']
    assert n in (36,4000) and tag in ARMS
    if (tag,n)==('plain',36):
        return None
    def pilot(arm):
        file=root/f'{ARMS[arm]}GrowplainS{s}U36.json'
        h=json.loads(file.read_bytes())
        assert h['stem']==file.stem and h['age']==1000*k+36
        assert h['solver_faults']==h['entropy_off']==0 and h['entropy_on']==36
        assert [r['seed'] for r in h['actions']]==[s,s+1]
        return h
    ref=pilot('plain')
    own=pilot(tag) if n==4000 else None
    ans={}
    for j,v in enumerate(ref['actions']):
        signal=v['before'][0],v['after'][0]
        target=None
        if own is not None:
            x=own['actions'][j]
            assert signal==(x['before'][0],x['after'][0])
            target=x['actions'][0]
        ans[s+j]=(*signal,target)
    return ans


def observe(emit,ref):
    """The baseline pilot establishes the two per-seed signatures. No reroll on later drift."""
    if ref is not None:
        return checked(emit,ref)
    log=[]
    def record(*v,**kwargs):
        emit(*v,**kwargs)
        if v[0]=='GROW_ACTION':
            _,s,t,b,a,x=v
            assert t==len(log)<32 and b!=a
            log.append(s)
        if v[0]=='GROW_BEFORE_UPDATE':
            assert log==[v[1]]*32
            emit('RESTART_INITIAL_OK',v[1],32)
    return record


def main():
    pin=Path(os.environ['A'])
    place=Path(sys.argv.pop(1))
    tag=sys.argv.pop(1)
    k=int(sys.argv.pop(1))
    n=int(os.environ['NIST_SEARCH_UPDATES'])
    assert Path(__file__).resolve().parent==pin and int(os.environ['NIST_SEARCH_FIRST'])==phase(k)['first']
    ref=trials(place,tag,k,n)
    script=pin/'train.py'
    sys.argv[0]=str(script)
    sys.path[0]=str(pin)
    import run_event
    assert Path(run_event.__file__).resolve()==(pin/'run_event.py').resolve()
    run_event.event=observe(run_event.event,ref)
    namespace=vars(sys.modules['__main__'])
    namespace.update(__file__=str(script),__cached__=None)
    exec(compile(script.read_bytes(),str(script),'exec'),namespace)


if __name__=='__main__':
    main()
