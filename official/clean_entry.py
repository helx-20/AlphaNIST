"""Substitute only the outer runner loop for isolated 20-step replays. Never save the altered model."""
import os
from pathlib import Path
import sys
import re


def build(path):
    source=path.read_text()
    marker='    trial=Trial.env()'
    assert source.count(marker)==1
    source=source.replace(marker,"""    import re
    tag=os.environ['REVIEW_TAG']
    assert re.fullmatch(r'Shadow130(Pilot|Formal)(Base|Both)[a-z]',tag)
    assert tag=='Shadow130'+os.environ['REVIEW_PART'].capitalize()+os.environ['CLEAN_METHOD'].capitalize()+os.environ['REVIEW_VERSION']
    Trial.folder=lambda self,root:root/'search'/tag
    trial=Trial.env()""")
    loop='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert source.count(loop)==1
    return compile(source.replace(loop,'    from clean_sample import measure\n    measure(self, trial)'),str(path),'exec')


if __name__=='__main__':
    filename=Path(os.environ['A'])/'train.py'
    sys.argv[0]=str(filename)
    exec(build(filename),dict(__name__='__main__',__file__=str(filename)))
