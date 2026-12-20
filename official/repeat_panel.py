"""Draw a fixed panel by source episode. Repeated slots retain their multiplicities."""
import json,random
from pathlib import Path

def panel(source,bank,sha):
    data=json.loads(Path(source).read_text())
    assert data['bank']==bank and data['horizon_steps']==375 and len(data['trials'])==8
    rng=random.Random(52000)
    rows=[]
    for task in range(5):
        groups=[[],[]]
        for j,r in enumerate(data['trials']):
            assert r['sha']==sha and r['seed']==8741+j and r['factor']==.9 and not r['excluded']
            assert r['lane']==list(range(2560))
            for i in range(task*512,(task+1)*512):
                y=r['outcome'][i]
                fail=int(any(y[:3]) or not y[3])
                groups[fail].append([task,j,i,r['slots'][i],r['tag'][i],fail])
        good,bad=groups
        assert len(bad)==[62,40,31,24,119][task]
        rng.shuffle(good)
        block=bad+good[:len(bad)]+[v[:-1]+[-1] for v in good[len(bad):256-len(bad)]]
        assert len(block)==256
        rng.shuffle(block)
        rows.extend(block)
    return rows
