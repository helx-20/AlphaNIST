"""Emit a short audit record from each worker in one stdout write."""
import sys


def event(*fields,flush=True):
    line=' '.join(str(x) for x in fields)+'\n'
    assert line.count('\n')==1
    sys.stdout.write(line)
    if flush:
        sys.stdout.flush()
