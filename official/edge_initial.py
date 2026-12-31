"""Check the 32 pre-update random transitions against the same 112k parent's reference run."""
import json,os,sys
from pathlib import Path


def trials(pin,tag,k,n):
    assert k==112 and tag in ('oneback','wideback') and n in (36,4000)
    data=json.loads((pin/'edge_draws.json').read_bytes())
    assert data['arm']==tag and len(data['reference'])==2
    a,b=data['reference']
    assert [a['seed'],b['seed']]==[94,95]
    for x in (a,b):
        assert len(x['before'])==len(x['after'])==32 and x['first']
    return {r['seed']:r for r in (a,b)}


def observe(emit,ref):
    progress=[]
    def record(*v,**kwargs):
        emit(*v,**kwargs)
        if v[0]=='GROW_ACTION':
            _,s,t,b,a,x=v
            assert len(progress)==t<32 and b!=a and s in ref
            progress.append((s,b,a,x))
        if v[0]=='GROW_BEFORE_UPDATE':
            _,s,_=v
            assert len(progress)==32 and all(p[0]==s for p in progress)
            r=ref[s]
            checks=([p[1] for p in progress]==r['before'],[p[2] for p in progress]==r['after'],
                    progress[0][3]==r['first'])
            if not all(checks):
                emit('RESTART_INITIAL_MISMATCH',s,*map(int,checks))
                raise RuntimeError('First draw does not match the designated record before optimizer')
            emit('RESTART_INITIAL_OK',s,32)
    return record


def main():
    pin=Path(os.environ['A'])
    sys.argv.pop(1)
    tag=sys.argv.pop(1)
    k=int(sys.argv.pop(1))
    n=int(os.environ['NIST_SEARCH_UPDATES'])
    assert Path(__file__).resolve().parent==pin and int(os.environ['NIST_SEARCH_FIRST'])==94
    ref=trials(pin,tag,k,n)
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
