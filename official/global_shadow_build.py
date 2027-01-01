"""Prepare independent data and review overlays without editing the original six-way scripts."""
from pathlib import Path
import sys


def construct(src,dest,part):
    assert part in ('runner','review')
    dest.mkdir()
    def put(f,changes=()):
        v=(src/f).read_text()
        for old,new,n in changes:
            assert v.count(old)==n,(f,old,n,v.count(old))
            v=v.replace(old,new)
        compile(v,f,'exec')
        (dest/f).write_text(v)
    if part=='runner':
        for f in ('clean_schedule.py','clean_orders.py','clean_shadow.py','clean_sample.py',
                  'global_quota.py','global_order.py'):
            put(f)
        put('clean_entry.py',[('    from clean_sample import measure',
            '    from global_order import activate\\n    activate()\\n    from clean_sample import measure',1)])
    else:
        put('clean_shadow_stats.py')
        put('global_shadow_stats.py')
        put('clean_shadow_pack.py',[
            ('from clean_shadow_stats import METHODS,N','from global_shadow_stats import METHODS,N',1),
            ('(6,2)','(7,2)',1),('n,2,6,2','n,2,7,2',3),
            ('n*6','n*7',3),('n,6','n,7',3),
            ("    assert rows('CLEAN_BOUNDS')","    assert len(rows('SHADOW_PLUS'))==2\n    assert rows('CLEAN_BOUNDS')",1)])


if __name__=='__main__':
    construct(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
