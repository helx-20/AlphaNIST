"""Endpoint allocation, pairing, signs and the control-model provenance."""
import numpy as np
import force_scale as fs
from force_scale_panel import NAMES,CODES,compare,at


def run():
    slots=np.broadcast_to([1,1,5,6],(5,5,4)).copy()
    cells={k:np.zeros_like(slots) for k in CODES}
    cells['M'][:]=[1,2,3,5]
    cells['C'][:]=[0,0,4,5]
    cells['MR'][:]=[1,5,0,0]
    cells['CR'][:]=[1,0,2,4]
    out=compare(cells,slots,200)
    assert out['family']==4
    assert [v['pp'] for v in out['items'].values()]==[50.,75.,-25.,-25.]
    assert all(v['se']>0 for v in out['items'].values())
    bad=dict(cells)
    bad['MR']=np.full_like(slots,7)
    try:
        compare(bad,slots,100)
    except AssertionError:
        pass
    else:
        raise ValueError('unrecognized label')
    names=[]
    for k,code in zip(NAMES,CODES,strict=True):
        m=fs.CELLS[k]
        assert fs.label(m)==at(92,code)[0]
        for i,s in enumerate(fs.SEEDS):
            stem=fs.evaluation(k,s)
            if code in ('M','MR') and i in (2,4):
                assert stem=='v97'+m+'92'
            else:
                assert stem==k
            names.append((stem,s))
    assert len(set(names))==20 and sum(n.startswith('k105') for n,s in names)==16
    print('control reuse, paired signs, force classes, slot weights and 20 endpoint identities checked')


if __name__=='__main__':
    run()
