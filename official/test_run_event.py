"""Unbuffered standard output must still receive each record as a single write."""
from contextlib import redirect_stdout
from io import StringIO

from run_event import event


class Capture(StringIO):
    def __init__(self):
        super().__init__()
        self.writes=[]

    def write(self,s):
        self.writes.append(s)
        return super().write(s)


def check():
    out=Capture()
    with redirect_stdout(out):
        for seed,hits in ((966,12),(967,13)):
            event('SEARCH_TRACE',seed,36,[4718592,hits,0,0,0.0])
    assert out.writes==['SEARCH_TRACE 966 36 [4718592, 12, 0, 0, 0.0]\n',
                        'SEARCH_TRACE 967 36 [4718592, 13, 0, 0, 0.0]\n']
    print('RUN_EVENT_OK')


if __name__=='__main__':
    check()
