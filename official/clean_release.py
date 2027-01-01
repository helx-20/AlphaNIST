"""Bind interim release checks to the end of each 32-step update; final tail checked per step."""
import hashlib
from pathlib import Path
import re
from inspect import getsource
import sys

def release_ok(cut,leg,lag):
    # commit_guard.check runs after each update, then on each extra validation step.
    if not (0<cut<=leg and lag>=0):
        return False
    regular=32*(leg-cut)
    if lag<=regular:
        return lag%32==0 and lag<=352
    return regular<350 and lag<=350


DELAY=getsource(release_ok)+'\n\n'


def bind(root,version,pin):
    assert re.fullmatch('[a-z0-9]+',version)
    src=root/('preflight155'+version)
    dest=root/('preflight155'+version+'r')
    manifest=(src/'files.sha').read_bytes()
    assert hashlib.sha256(manifest).hexdigest()==pin
    out={}
    for row in manifest.decode().splitlines():
        h,f=row.split('  ')
        assert Path(f).name==f and f not in out
        b=(src/f).read_bytes()
        assert hashlib.sha256(b).hexdigest()==h
        out[f]=b.decode()
    def patch(f,a,b):
        assert out[f].count(a)==1,(version,f,a)
        out[f]=out[f].replace(a,b)
    patch('clean_review.py','def checkpoint(job,log,u,lr):',
          DELAY+'def checkpoint(job,log,u,lr,leg=None):')
    patch('clean_review.py','T*u<=int(verified[2])<=T*u+350',
          'release_ok(u,u if leg is None else leg,int(verified[2])-T*u)')
    patch('clean_snapshot.py',"['last_lr'])","['last_lr'],leg=n)")
    table=[]
    for f,s in out.items():
        compile(s,f,'exec')
        table.append(hashlib.sha256(s.encode()).hexdigest()+'  '+f+'\n')
    dest.mkdir()
    for f,s in out.items():
        (dest/f).write_text(s)
    raw=''.join(table).encode()
    (dest/'files.sha').write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test():
    scope={}
    exec(DELAY,scope)
    ok=scope['release_ok']
    for k in range(21):
        # For each possible last pre-save episode remainder, find first observation.
        seen=list(range(0,32*k+1,32))+list(range(32*k+1,32*k+351))
        first={next(x for x in seen if x>=d) for d in range(351)}
        assert first=={x for x in range(-1,409) if ok(1000,1000+k,x)}
    assert not ok(0,2000,0) and not ok(2001,2000,0)


if __name__=='__main__':
    test()
    for item in sys.argv[1:]:
        v,pin=item.split('=')
        print(v,bind(Path('.'),v,pin))
