"""Stop before any update on a first-pool RNG mismatch. No state changes or reseeding."""
import sys
import os
from pathlib import Path
import json
from hashlib import sha256


def checked(emit,rows):
    ref={r['seed']:r for r in rows}
    assert list(ref)==[80,81]
    progress=[]
    def wrapped(*fields,**kwargs):
        emit(*fields,**kwargs)
        if fields[0]=='GROW_ACTION':
            _,s,t,b,a,x=fields
            r=ref[int(s)]
            assert t==len(progress) and t<32
            progress.append((s,b==r['before'][t],a==r['after'][t],t!=0 or x==r['actions'][0]))
        if fields[0]=='GROW_BEFORE_UPDATE':
            _,s,x=fields
            if (len(progress)!=32 or any(r!=(s,True,True,True) for r in progress)
                    or x!=ref[int(s)]['update']):
                emit('PACKET_STREAM_MISMATCH',s,len(progress))
                raise RuntimeError('First-pool random stream mismatch before optimizer')
            emit('PACKET_STREAM_OK',s,32)
    return wrapped


def main():
    pin=Path(os.environ['A'])
    proof=Path(sys.argv.pop(1))/'MixedGrowplainS80U36.json'
    raw=proof.read_bytes()
    assert sha256(raw).hexdigest()=='6316fda48f1f51e91a71cf1b94d0815640cf30fba59f1bb8dd2ad3ef91ba715f'
    assert os.environ['NIST_SEARCH_UPDATES'] in ('36','2000')
    script=pin/'train.py'
    sys.argv[0]=str(script)
    sys.path[0]=str(pin)
    import run_event
    assert Path(run_event.__file__).resolve()==(pin/'run_event.py').resolve()
    run_event.event=checked(run_event.event,json.loads(raw)['actions'])
    # Retain the original __main__ namespace for Isaac and torch.
    namespace=vars(sys.modules['__main__'])
    namespace.update(__file__=str(script),__cached__=None)
    exec(compile(script.read_bytes(),str(script),'exec'),namespace)


if __name__=='__main__':
    main()
