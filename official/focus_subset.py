"""Portable read-only actor and critic subsets for the first thousand updates."""
from pathlib import Path
from hashlib import sha256
import re,os,sys
import torch

ARMS=('focusbase','focuspair','focusmean','riskmean')
AGES=tuple(range(72200,73001,200))
KEYS=('actor_state_dict','critic_state_dict')
BASE='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
FILE='FocusSubset89.pt'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def prefix(raw):
    rows=[v for v in raw.splitlines(keepends=True) if v.startswith(b'VERIFIED ')]
    rows=rows[:5]
    assert len(rows)==5
    files={}
    for age,row in zip(AGES,rows,strict=True):
        _,name,t,seen=row.decode().strip().split()
        p=Path(name)
        assert p.is_absolute() and p.name==f'model_{age}.pt' and int(t)==32*(age-72000)
        assert int(seen) in (int(t)+320,int(t)+352)
        files[age]=p
    assert len({p.parent for p in files.values()})==1
    end=raw.index(rows[-1])+len(rows[-1])
    return files,sha256(raw[:end]).hexdigest()


def fingerprint(d):
    assert set(d)==set(KEYS)
    h=sha256()
    for name in KEYS:
        params=d[name]
        assert 20<=len(params)<=64
        for k,v in sorted(params.items()):
            assert torch.is_tensor(v) and torch.isfinite(v).all()
            h.update(repr((name,k,str(v.dtype),tuple(v.shape))).encode())
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def extract(p,age):
    raw=p.read_bytes()
    import io
    v=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    assert v['iter']==age
    o=v['optimizer_state_dict']
    assert {int(q['step']) for q in o['state'].values()}=={20*(age+1)}
    assert len(o['param_groups'])==1 and 0.<o['param_groups'][0]['lr']<1.
    data={k:dict(v[k]) for k in KEYS}
    assert (data['actor_state_dict']['distribution.std_param']>0).all()
    record=dict(age=age,sha=sha256(raw).hexdigest(),weights=fingerprint(data),adam=20*(age+1),
                lr=o['param_groups'][0]['lr'])
    return record,data


def gather(h):
    z={}
    for m in ARMS:
        stem='Renew'+m.capitalize()+'S74U4000'
        b=Path(stem+'.log').read_bytes()
        files,stamp=prefix(b)
        src=[v.split()[1] for v in b.decode().splitlines() if v.startswith('CONTINUE ')]
        assert len(src)==2 and src[0]==src[1] and digest(Path(src[0]))==BASE
        records={}
        params={}
        for age,p in files.items():
            assert p.resolve().is_relative_to((h/'work/jobs'/stem/'logs').resolve())
            records[age],a=extract(p,age)
            if age<73000:
                params[age]=a
        z[m]=dict(stamp=stamp,records=records,params=params)
    assert len(set(v['sha'] for a in z.values() for v in a['records'].values()))==20
    return z


def pack(h):
    torch.set_num_threads(2)
    dst=Path(FILE)
    z=gather(h)
    if not dst.is_file():
        temp=dst.with_suffix(f'.pt.part-{os.getpid()}')
        with temp.open('xb') as f:
            torch.save(z,f)
        os.link(temp,dst)
        temp.unlink()
    t=torch.load(dst,map_location='cpu',weights_only=True)
    for m,u in z.items():
        assert u['stamp']==t[m]['stamp'] and u['records']==t[m]['records']
        for age in AGES[:-1]:
            assert fingerprint(t[m]['params'][age])==u['records'][age]['weights']
    print('FOCUS_SUBSET',digest(dst))


if __name__=='__main__':
    assert len(sys.argv)==2
    os.umask(0o077)
    pack(Path(sys.argv[1]))
