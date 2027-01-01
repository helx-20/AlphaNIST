"""Pin the four-rank checkpoint loader before a fresh pilot. Two-rank packages stay unchanged."""
from pathlib import Path
import sys
from clean_high import sealed, write, digest

SOURCES={"gdn":["328fd5ae01cccbf86e728241220530f6580d362ac495d2d8acbb2bbdb1f9a633","f8b7c85cd4eea1c36160ba1fe8764a3b94fdfeed0c9b38cd52e7910b63fbcfeb"],"gdp":["c107e78bbb01eb542d9d1459345382d6e41f0a3aca7fc00307fbb2f176c0dc66","c6556df9456d42a3a82cce88b5d7f1b0d87d173a34593624f35b6f0712450ad7"]}


def patch(p):
    assert digest(p.encode())=='02fe99a8df999753ae8d090326844882863b39771c536c780cb54eb7a93092f7'
    for x,y in [('dist.get_world_size() != 2','dist.get_world_size() != 4'),
                ('Expected two synchronized ranks','Expected four synchronized ranks'),
                ('checkpoints = [None, None]','checkpoints = [None] * 4'),
                ('if checkpoints[0] != checkpoints[1]:','if any(q != str(path) for q in checkpoints):')]:
        assert p.count(x)==1
        p=p.replace(x,y)
    compile(p,'continuation.py','exec')
    return p


def make(w,orig):
    s=patch((orig/'continuation.py').read_text())
    for version,(code,reader) in SOURCES.items():
        b=sealed(w/('clean130'+version),'version.sha',code)
        t=sealed(w/('preflight155'+version),'files.sha',reader)
        assert 'core/continuation.py' not in b
        b['core/continuation.py']=s
        new=version+'a'
        for d,f in [(b,'core/clean_ancestor.py'),(t,'clean_review.py'),(t,'clean_snapshot.py')]:
            assert d[f].count(repr(version))==1
            d[f]=d[f].replace(repr(version),repr(new))
            compile(d[f],f,'exec')
        print('FOUR',new,write(w/('clean130'+new),b,'version.sha'),write(w/('preflight155'+new),t,'files.sha'))


if __name__=='__main__':
    make(Path(sys.argv[1]),Path(sys.argv[2]))
