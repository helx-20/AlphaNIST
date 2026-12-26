"""Synthetic runner fixture: table identity, pilot isolation and the original training hook."""
from types import ModuleType
from unittest.mock import patch
import sys
from mirror_tables import table_for,blocks_for,build


class File:
    @staticmethod
    def read_text():
        return ('def call(self,trial):\n    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()\n'
                'call(1,2)\n')


def test():
    expected={}
    for i,name in [(27,'ten'),(28,'slot')]:
        a,b=blocks_for(i==28)
        starts=[j for _,j in a]
        assert starts==[1000*i+z for z in (100,196,292)] and b==i*1000+910
        for point in starts+[b]:
            expected[point]=name
    mock=ModuleType('refit_run')
    seen=[]
    mock.measure=lambda runner,trial,**kw:seen.append((runner,trial,kw))
    with patch.dict(sys.modules,refit_run=mock):
        for point,name in expected.items():
            assert table_for(point)==name
            exec(build(File(),point),{})
            assert seen[-1]==(1,2,dict(capacity=True,transport=True,mirror=True,cut=name=='slot'))
    assert len(seen)==8
    for point in [21100,21910,26100,26910,27101,27911,28293,28913,29100,0,-1000]:
        try:
            build(File(),point)
        except ValueError:
            pass
        else:
            raise AssertionError('wrong start admitted')
    print('Both sampling tables, six blocks, two pilots and foreign starts checked')


if __name__=='__main__':
    test()
