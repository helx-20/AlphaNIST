"""Use the exact A/B/C source records but accept new training only in a separate D directory."""
from finish_lock import (ORIGINS,FIRST,SEEDS,PILOT,STEPS,BASE,TRIALS as ORIGINAL,
                         spec as standard_spec,source as standard_source,expand as standard_expand)

TRIALS=('finishpd','finishtd')
INTERNAL=tuple(k[:-1]+'d' if k.endswith('c') else k for k in ORIGINAL)


def reference(name):
    assert name in TRIALS
    return name[:-1]+'c'


def source(name):
    return standard_source(reference(name))


def spec(name,n):
    _,arm=standard_spec(reference(name),n)
    assert arm=='tree'
    return f'Search{name.capitalize()}S{FIRST}U{n}',arm


def expand(doc):
    entries=standard_expand(doc)
    return {k:entries[reference(k) if k in TRIALS else k] for k in INTERNAL}
