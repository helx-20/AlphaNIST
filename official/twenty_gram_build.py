"""Add passive, sparse readout to the same 20-minibatch allocation."""
from pathlib import Path
import sys
from twenty_build import apply


def build(root,out):
    apply(root,out)
    src=Path(__file__).with_name('clean_gram.py')
    q=src.read_text()
    compile(q,src.name,'exec')
    (out/src.name).write_text(q)
    p=out/'clean_twenty.py'
    a=p.read_text()
    s='    return full,normalized'
    assert a.count(s)==1
    result=a.replace(s,'    from clean_gram import record\n    record(drawer,u,q,counts,offset,summary)\n'+s)
    compile(result,p.name,'exec')
    p.write_text(result)


if __name__=='__main__':build(*map(Path,sys.argv[1:]))
