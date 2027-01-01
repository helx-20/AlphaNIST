"""Initialize an isolated diagnostic using the 112k adaptive training snapshot. Only replay isolated updates, then restore."""
import os
from pathlib import Path
import sys


def build(path):
    body=path.read_text()
    marker='    trial=Trial.env()'
    assert body.count(marker)==1
    body=body.replace(marker,"""    from pathlib import Path
    import re
    tag=os.environ['METER_LABEL']
    assert re.fullmatch(r'Six97(Pilot|Formal)[a-z]',tag) and tag[5:-1].lower()==os.environ['METER_PART']
    Trial.folder=lambda self,root:root/'search'/tag
    trial=Trial.env()""")
    before='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert body.count(before)==1
    return compile(body.replace(before,'    from six_meter import measure\n    measure(self, trial)'),str(path),'exec')


if __name__=='__main__':
    file=Path(os.environ['A'])/'train.py'
    sys.argv[0]=str(file)
    exec(build(file),dict(__name__='__main__',__file__=str(file)))
