"""Build a training package from a sealed package changing only the constraint-row workspace."""
from pathlib import Path
import hashlib
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(src, dest, pin, rows):
    assert rows in (448,512,576,640,768) and not dest.exists()
    data=(src/'version.sha').read_bytes()
    assert sha(data)==pin
    output={}
    changed=[]
    for line in data.decode().splitlines():
        h,name=line.split('  ')
        assert name not in output and (src/name).resolve().is_relative_to(src.resolve())
        raw=(src/name).read_bytes()
        assert sha(raw)==h
        if name in ('clean_engine.py','core/clean_engine.py'):
            assert raw.count(b'\nROWS=384\n')==1
            raw=raw.replace(b'\nROWS=384\n',f'\nROWS={rows}\n'.encode())
            compile(raw,name,'exec')
            changed.append(name)
        output[name]=raw
    assert sorted(changed)==['clean_engine.py','core/clean_engine.py']
    assert output['clean_engine.py']==output['core/clean_engine.py']
    dest.mkdir()
    for name,raw in output.items():
        f=dest/name
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as fp:
            fp.write(raw)
    body=''.join(sha(raw)+'  '+name+'\n' for name,raw in output.items()).encode()
    (dest/'version.sha').write_bytes(body)
    return sha(body)


if __name__=='__main__':
    a,b,p,w=sys.argv[1:]
    print(build(Path(a),Path(b),p,int(w)))
