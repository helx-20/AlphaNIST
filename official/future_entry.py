"""Execute the pinned training setup only. Replace learn/save with frozen measurement."""
import os
from pathlib import Path
import sys


def build(path):
    setup=path.read_text()
    st='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert setup.count(st)==1
    body=setup.replace(st,'    from refit_run import measure\n    measure(self,trial,capacity=True,transport=True,control=True,future=True)')
    return compile(body,str(path),'exec')


if __name__=='__main__':
    fp=Path(os.environ['A'])/'train.py'
    sys.argv[0]=str(fp)
    exec(build(fp),dict(__name__='__main__',__file__=str(fp)))
