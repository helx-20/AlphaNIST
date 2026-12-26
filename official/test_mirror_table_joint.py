"""Use a completed risk trial for schema checks, never as a substitute for a new table."""
from copy import deepcopy
from pathlib import Path
import json
from mirror_table_joint import KINDS,check_one,RISK_INPUT,FIRST,CODE,ACTIVE


def check(root):
    base=json.loads((root/'mirror76pilot.json').read_bytes())
    part=json.loads((root/'mirror76formal.json').read_bytes())
    seen={k:set() for k in KINDS}
    assert check_one(0,'pilot',base,base,seen,None).shape==(4,14)
    assert check_one(0,'formal',part,base,seen,RISK_INPUT[0]).shape==(288,14)
    assert len(seen['initial'])==584
    sample=deepcopy(base)
    sample.update(identifier='fz41',version=CODE[1],actual=ACTIVE[1],original=ACTIVE[0],
                  proposal_name='ten',discarded=[420]*8)
    for i,rec in enumerate(sample['records']):
        rec['index']=FIRST[1]+810+i//2
        for k in KINDS:
            rec[k]=f'new-{k}-{i}'
    assert check_one(1,'pilot',sample,base,deepcopy(seen),None).shape==(4,14)
    def reject(edit):
        a=deepcopy(sample)
        edit(a)
        try:
            check_one(1,'pilot',a,base,deepcopy(seen),None)
        except AssertionError:
            return
        raise AssertionError('bad record accepted')
    for k in KINDS:
        for other in (part,base,sample):
            reject(lambda a:a['records'][1].update({k:other['records'][0][k]}))
    reject(lambda a:a.update(actual=ACTIVE[2]))
    reject(lambda a:a.update(decision=ACTIVE[1]))
    reject(lambda a:a.update(early=32))
    reject(lambda a:a.update(max_gap=.001))
    reject(lambda a:a['records'][0].update(rank=1))
    reject(lambda a:a['records'][0].update(index=FIRST[1]))
    reject(lambda a:a['records'][0].update(lengths=[1,1,1]))
    reject(lambda a:a['records'][0].update(union=0))
    reject(lambda a:a['records'][0].update(new=3))
    reject(lambda a:a['records'][0].update(reference=4))
    reject(lambda a:a['measure'][2].__setitem__(8,1.))
    reject(lambda a:a['measure'][3].__setitem__(5,1.))
    reject(lambda a:a['measure'][3].__setitem__(11,1.))
    print('Checked pilot and formal together, rejected overlaps, wrong credit lengths, table and digest swaps')


if __name__=='__main__':
    check(Path(__file__).parent)
