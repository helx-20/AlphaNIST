"""Verify the non-contiguous physical layout for the four-rank clean rollout."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys

SHA={'full':'d13f0e7bc4bb8d0a828ce669969ea5199a50617d67aedc92ae8f5c6f72573e90', 'prefix':'28df91b5a0c505a2733e46cbd510ff3b03b5dff7d3b300bd52d4bb84ff06f97f'}
OLD='host[1:-2]==[str(int(host[1])+j) for j in range(R)]'
NEW="host[1:-2]==['0','1','6','7']"


def layout(src):
    assert src.count(OLD)==1
    out=src.replace(OLD,NEW)
    assert out.replace(NEW,OLD)==src
    compile(out,'clean_review.py','exec')
    return out


def build(original,destination,mode):
    index=original/'files.sha'
    assert sha256(index.read_bytes()).hexdigest()==SHA[mode]
    data={}
    for entry in index.read_text().splitlines():
        h,name=entry.split()
        assert name==Path(name).name and name not in data
        data[name]=(original/name).read_bytes()
        assert sha256(data[name]).hexdigest()==h
    assert set(data)=={'clean_review.py','clean_snapshot.py','global_reconcile.py'}
    data['clean_review.py']=layout(data['clean_review.py'].decode()).encode()
    destination.mkdir(exist_ok=False)
    for name,v in data.items():
        (destination/name).write_bytes(v)
    digest=''.join(sha256(v).hexdigest()+'  '+name+'\n' for name,v in sorted(data.items()))
    (destination/'files.sha').write_text(digest)
    return sha256(digest.encode()).hexdigest()


def test():
    match=layout('def accepted(host):\n    return '+OLD)
    ns={}
    exec(compile(match,'layout','exec'),ns)
    rows=[q for q in permutations('01234567',4) if ns['accepted'](['task',*q,'lab','code'])]
    assert rows==[('0','1','6','7')]
    for q in ['016','01677','0166','']:
        assert not ns['accepted'](['task',*q,'lab','code'])


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        source,dest,mode=sys.argv[1:]
        print(mode,build(Path(source),Path(dest),mode))
    else:
        print('Only physical GPU order 0,1,6,7 accepted')
