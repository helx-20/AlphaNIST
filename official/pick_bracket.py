"""Compare action RNG states to the ordinary policy of the same pair of seeds.
For a restart from different policies the action tensors need not match.
The formal run must additionally agree with its own 36-update pilot.
"""
import json
from pathlib import Path
import os,sys
from hashlib import sha256

BASES={82:'25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc',
       84:'1988596de7cf0f2283e2db22b255b93b50ab9348187215bd044b58b4e13f4ce9'}


def ordinary(folder,first):
    filename=f'SearchGrowplainS{first}U4000.json'
    raw=(Path(folder)/filename).read_bytes()
    assert sha256(raw).hexdigest()==BASES[first]
    doc=json.loads(raw)
    assert doc['stem']==filename[:-5] and doc['solver_faults']==0
    assert [a['seed'] for a in doc['actions']]==[first,first+1]
    return doc


def compare(a,b,first,same_length=True,same_parent=False):
    assert len(a)==len(b)==2
    diffs=[]
    for seed,x,y in zip((first,first+1),a,b,strict=True):
        assert x['seed']==y['seed']==seed
        for k in ('before','after'):
            assert len(x[k])==32 and x[k]==y[k]
        if same_length:
            assert x['update']==y['update']
        assert len(x['actions'])==len(y['actions'])==32
        changed=[j for j in range(32) if x['actions'][j]!=y['actions'][j]]
        if same_parent:
            assert 0 not in changed
        diffs.append(dict(seed=seed,changed=len(changed),first=changed[0] if changed else None))
    return diffs


def evidence(doc,first,root=Path('.')):
    base=ordinary(root,first)
    # The parent policy and risk scores have changed. Compare uniform draws before CDF mapping.
    assert doc['bank']==base['bank'] and doc['sim']==base['sim']
    assert [r[0] for r in doc['first']]==[r[0] for r in base['first']]
    return dict(ordinary=BASES[first],changes=compare(doc['actions'],base['actions'],first,False))


def checked(emit,first,base,pilot):
    refs={r['seed']:r for r in base}
    assert list(refs)==[first,first+1]
    if pilot is not None:
        compare(pilot,base,first,False)
    rows=[]
    def wrapped(*fields,**kw):
        emit(*fields,**kw)
        if fields[0]=='GROW_ACTION':
            _,s,t,b,a,x=fields
            r=refs[s]
            assert t==len(rows) and t<32
            ok=b==r['before'][t] and a==r['after'][t]
            if pilot is not None and t==0:
                ok=ok and x==pilot[s-first]['actions'][0]
            rows.append((s,ok))
        if fields[0]=='GROW_BEFORE_UPDATE':
            _,s,x=fields
            if len(rows)!=32 or not all(r==(s,True) for r in rows) or (
                    pilot is not None and x!=pilot[s-first]['update']):
                emit('PACKET_STREAM_MISMATCH',s,len(rows))
                raise RuntimeError('First-pool random stream mismatch before optimizer')
            emit('PACKET_STREAM_OK',s,32)
    return wrapped


def main():
    folder=Path(sys.argv.pop(1))
    pin=Path(os.environ['A'])
    first=int(os.environ['NIST_SEARCH_FIRST'])
    n=int(os.environ['NIST_SEARCH_UPDATES'])
    assert n in (36,2000) and first in BASES
    base=ordinary(folder,first)
    pilot=None
    if n==2000:
        proof=folder/(os.environ['PICK_STEM']+'36.json')
        raw=proof.read_bytes()
        assert sha256(raw).hexdigest()==os.environ['PICK_PILOT']
        p=json.loads(raw)
        assert p['updates']==36 and p['stem']==proof.stem and p['solver_faults']==0
        assert p['code']==pin.with_suffix('.commit').read_text().strip()
        pilot=p['actions']
    script=pin/'train.py'
    sys.argv[0]=str(script)
    sys.path[0]=str(pin)
    import run_event
    assert Path(run_event.__file__).resolve()==(pin/'run_event.py').resolve()
    run_event.event=checked(run_event.event,first,base['actions'],pilot)
    namespace=vars(sys.modules['__main__'])
    namespace.update(__file__=str(script),__cached__=None)
    exec(compile(script.read_bytes(),str(script),'exec'),namespace)


if __name__=='__main__':
    main()
