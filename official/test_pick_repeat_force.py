"""A square bank-by-task layout must still preserve each trial's address."""
from pathlib import Path
import json,sys
import numpy as np
from pick_repeat_panel import aligned_force,AXES,BANKS,batch
from force_panel import types


def main():
    safety=np.zeros((5,5,4096),bool)
    safety[1,3,100]=True
    safety[0,2,301]=True
    safety[3,3,85]=True
    a=safety.copy()
    a[3,3,85]=False
    assert aligned_force(list(a),safety)==[0,0,1,1,0]
    try:
        aligned_force(list(a.swapaxes(0,1)),safety)
    except AssertionError:
        pass
    else:
        raise AssertionError('task-major layout incorrectly accepted')
    if len(sys.argv)==1:
        return
    root=Path(sys.argv[1])
    age=int(sys.argv[2])
    assert age in (85,86)
    for code in AXES:
        label='yp'+code.lower()+str(age)
        hits=[]
        labels=[]
        direct=np.zeros(5,int)
        for seed in BANKS:
            rows=json.loads((root/'fiveBanks'/str(seed)/(label+'.json')).read_bytes())['trials']
            bits=np.array([r['outcome'] for r in rows])
            tim=np.array([r['length'] for r in rows])
            kind=batch(types(bits,tim))
            hits.append(batch(bits[...,1]).astype(bool))
            labels.append(np.isin(kind,[1,2,3,4]))
            np.testing.assert_array_equal(hits[-1],np.isin(kind,[1,2,3]))
            for r in rows:
                col=r['flags'].index('assembly_contact_force')
                for j,v in enumerate(r['outcome']):
                    direct[j//512]+=int(v[col])
        y=np.stack(labels)
        total=aligned_force(hits,y)
        np.testing.assert_array_equal(direct,total)
        print(age,label,total,'wrong-axis exceptions',int((np.stack(hits,axis=1)&~y).sum()))


if __name__=='__main__':
    main()
