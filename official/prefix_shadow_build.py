"""Keep the frozen six- and seven-way readers intact. Only the new experiment gets eight columns."""
from pathlib import Path
import sys
from global_shadow_build import construct


def add(src,dest,part):
    construct(src,dest,part)
    def edit(p,subs):
        body=p.read_text()
        for old,new,count in subs:
            assert body.count(old)==count,(old,count,body.count(old))
            body=body.replace(old,new)
        compile(body,p.name,'exec')
        p.write_text(body)
    if part=='runner':
        for name in ('prefix_order.py','prefix_shadow.py'):
            (dest/name).write_bytes((src/name).read_bytes())
        edit(dest/'clean_entry.py',[('from global_order import activate','from prefix_shadow import activate',1)])
    else:
        (dest/'prefix_shadow_stats.py').write_bytes((src/'prefix_shadow_stats.py').read_bytes())
        edit(dest/'clean_shadow_pack.py',[
            ('from global_shadow_stats import METHODS,N','from prefix_shadow_stats import METHODS,N',1),
            ('(7,2)','(8,2)',1),('n,2,7,2','n,2,8,2',3),('n*7','n*8',3),('n,7','n,8',3),
            ("    assert len(rows('SHADOW_PLUS'))","    assert len(rows('SHADOW_PREFIX'))==2\n    assert len(rows('SHADOW_PLUS'))",1)])


if __name__=='__main__':
    add(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
