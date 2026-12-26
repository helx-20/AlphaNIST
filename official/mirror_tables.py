"""Original antithetic order and pairing, with a separately bound reset distribution."""
import os
from pathlib import Path
import sys

DECADES={'ten':27,'slot':28}


def blocks_for(slot):
    assert type(slot) is bool
    begin=DECADES['slot' if slot else 'ten']*1000
    return tuple((name,begin+100+96*i) for i,name in enumerate(('First','Second','Third'))),begin+910


def table_for(begin):
    for name in DECADES:
        parts,pilot=blocks_for(name=='slot')
        if begin in {pilot,*[a for _,a in parts]}:
            return name
    raise ValueError('unregistered mirror-table batch')


def build(path,begin):
    name=table_for(begin)
    s=path.read_text()
    step='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert s.count(step)==1
    code='    from refit_run import measure\n    measure(self,trial,capacity=True,transport=True,mirror=True,cut='+str(name=='slot')+')'
    return compile(s.replace(step,code),str(path),'exec')


if __name__=='__main__':
    fp=Path(os.environ['A'])/'train.py'
    sys.argv[0]=str(fp)
    exec(build(fp,int(os.environ['FROZEN_BEGIN'])),dict(__name__='__main__',__file__=str(fp)))
