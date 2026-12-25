"""Read only the proposal admitted by the fixed-table decision. No re-estimation in the trainer."""
from hashlib import sha256
from pathlib import Path
import io
import json
import os
import re

PINS={
    'ten':dict(
        law='f998fcd05aef7e97f452364a8e165e0658d07fb50530695f5ca4b71495cb7061',
        array='93312d7eaf0c5ea45dd58e20494674c977b4bade90fc87a69193d86f83a60941',
        table='507a6f947cad36030df3623924a745087f3e934baa56a1109963b63989eb7879',
        ratio='646307ef79c5cfec394ee0a07ad1db82c8ae488c58d6900395984c5513865488'),
    'slot':dict(
        law='99d0674aa15cd824e2d70e3669546b0247152efdd8d338a18c12cd5fce0e5c32',
        array='fa1b84112c2d6d102c8fb294db1d1d0117944984d95dee90cc4dcd76c3f653cb',
        table='dcccf65fe6dca849c406166d8a87463ff21d4b04906f3552b792e3fcc1019319',
        ratio='a6b0acd2ea3eb9eea7ac47ea5bafeb802ebec2a614986da3d6289c7d02269be2'),
}
TAGS=('fixedplain','fixedfork')
FLOOR=8
CAP=40
FIT='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
PLAN='ab61fe1fe43521f421f9d3c7bd20d9e9882bdc710b5217452f7d1896ece32b0e'
ORIGIN='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'


def admitted(gate):
    assert gate['train'] is True and gate['stop'] is None and gate['plan']==PLAN
    assert (gate['split_limit'],gate['age_floor'],gate['start'],gate['fit'])==(CAP,FLOOR,ORIGIN,FIT)
    name=gate['selected']
    assert name in PINS
    pins=PINS[name]
    assert all(gate[k]==pins[k] for k in ('array','law'))
    ev=gate['evidence']
    assert ev['ten_paired']=='pass' and ev['ten_direct']!='reverse' and ev['within']=='pass'
    assert all(ev[k]!='reverse' for k in ('current80','uniform80'))
    assert all(s in ('pass','reverse','unresolved') for s in ev.values())
    prefer=(all(ev[k]=='pass' for k in ('slot_on_ten','slot_on_slot','slot_vs_original'))
            and all(ev[k]!='reverse' for k in ('direct_ten','direct_risk')))
    assert name==('slot' if prefer else 'ten')
    return pins


def certificate(directory,expected):
    raw=(directory/'fixed.json').read_bytes()
    assert re.fullmatch('[0-9a-f]{64}',expected) and sha256(raw).hexdigest()==expected
    return admitted(json.loads(raw))


def prob(pins):
    import numpy as np
    data=Path(os.environ['NIST_FIXED_TABLE']).read_bytes()
    assert sha256(data).hexdigest()==pins['array']
    q=np.load(io.BytesIO(data),allow_pickle=False)
    assert q.shape==(262144,) and q.dtype==np.float64 and q.flags.c_contiguous
    assert sha256(q.tobytes()).hexdigest()==pins['law']
    assert q.min()>=.5/len(q) and abs(q.sum()-1)<1.e-12
    return q


def score_table(cells,risk):
    """Risk remains an audited diagnostic. Only the cell populations are needed for p."""
    import torch
    from more_plan import FIXED
    from pool_catalog import prior_score_table
    from target_training import fingerprint
    p,_=prior_score_table(cells,risk)
    q=torch.from_numpy(prob(FIXED))
    assert fingerprint([p,q])==FIXED['table']
    weight=(p/q).float()
    assert fingerprint([weight])==FIXED['ratio'] and 0<weight.min() and weight.max()<2.097
    return p,q


def observe_refit(draw,tick,scores):
    """Verify an unchanged proposal, including the unconsumed uniform sequence."""
    import torch
    from target_training import fingerprint
    from more_plan import FIXED
    before=[t.clone() for t in (draw.buffer,draw.cdf,draw.ratio,draw.ratios)]
    state=draw.generator.get_state().clone()
    pos=draw.total
    tv=draw.change(tick,scores)
    buffer,cdf,ratio,versions=before
    assert tv==0. and draw.total==pos and torch.equal(state,draw.generator.get_state())
    assert torch.equal(draw.buffer,buffer) and torch.equal(draw.cdf,cdf)
    assert torch.equal(draw.ratio,ratio) and torch.equal(draw.ratios[:-1],versions)
    assert all(torch.equal(v,ratio) for v in draw.ratios)
    assert all(torch.equal(q,draw.q) for q in draw.tables)
    assert fingerprint([draw.p,draw.q])==FIXED['table'] and fingerprint([ratio])==FIXED['ratio']
    return tv,fingerprint([buffer]),buffer.numel()
