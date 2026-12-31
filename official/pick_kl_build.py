"""Reproducible scratch overlays on the two already sealed 86k continuation pilots."""
from hashlib import sha256
from pathlib import Path
import sys

PAIRS={'wpick':('pick88wpickv1','5345348','bfaeb31678805c645f2da4f6ffdc14798b24d3022eb1f0680618f39738699cbc'),
       'mixed':('pick88mixedv2','23b2fb0','03a0a9c8e6676664717622d45c34a9016f9b35d1dd9950527600425dcce2df0f')}


def transform(name,arm,raw):
    assert arm in PAIRS
    if name=='search_trial.py':
        edits=[("family='"+arm.capitalize()+"'","family='Kl"+arm+"'")]
    elif name=='weighted_ppo.py':
        edits=[("        group['lr']=alg.learning_rate\n","        group['lr']=alg.learning_rate\n    return measured\n"),
               ("            adapt(alg,kl,w)\n","""            previous=alg.learning_rate
            measured=adapt(alg,kl,w)
            from pick_kl_trace import observe
            observe(alg,b,kl,w,measured,previous,calls)
""")]
    else:
        return raw
    for a,b in edits:
        assert raw.count(a.encode())==1
        raw=raw.replace(a.encode(),b.encode())
    compile(raw,name,'exec')
    return raw


def build(parent,out,arm,mode):
    name,rev,digest=PAIRS[arm]
    assert parent.name==name+'-'+rev and parent!=out and mode in ('create','check')
    manifest=parent/(name+'.sha')
    assert sha256(manifest.read_bytes()).hexdigest()==digest
    items={}
    changed=[]
    for line in manifest.read_text().splitlines():
        h,key=line.split('  ')
        p=parent/key
        assert p.resolve().is_relative_to(parent.resolve()) and not p.is_symlink()
        raw=p.read_bytes()
        assert sha256(raw).hexdigest()==h and key not in items
        v=transform(p.name,arm,raw) if key.startswith(name+'/') else raw
        if v!=raw:changed.append(p.name)
        items[key]=v
    assert sorted(changed)==['search_trial.py','weighted_ppo.py']
    src=Path(__file__).with_name('pick_kl_trace.py')
    assert name+'/'+src.name not in items
    items[name+'/'+src.name]=src.read_bytes()
    seal=''.join(sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(items.items())).encode()
    items[name+'.sha']=seal
    if mode=='create':
        out.mkdir()
        for key,data in items.items():
            p=out/key
            p.parent.mkdir(exist_ok=True)
            with p.open('xb') as f:f.write(data)
    assert {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts}==set(items)
    for key,data in items.items():
        p=out/key
        assert not p.is_symlink() and p.read_bytes()==data
    print(sha256(seal).hexdigest(),arm,len(items))


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
