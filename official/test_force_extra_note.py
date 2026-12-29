"""Generate synthetic files with both panel sizes and verify all reconstructed intervals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from contextlib import redirect_stdout
from io import StringIO
import json
import numpy as np

import force_extra_note as note
import touch_stats as calc
from force_scale_panel import compare
from force_panel import counts,transfers


def save(p,x):
    p.write_text(json.dumps(x,allow_nan=False))
    return sha256(p.read_bytes()).hexdigest()


def test(root):
    rng=np.random.default_rng(785)
    codes=('M','MR','C','CR')
    y={k:rng.integers(0,6,(5,5,4096)) for k in codes}
    ids=np.stack([rng.permutation(np.arange(4096)%(1501+int(k<5))) for k in range(25)]).reshape(5,5,4096)
    tab={k:counts(y[k]).tolist() for k in codes}
    trans={k+'_to_'+j:transfers(y[k],y[j]) for k,j in (('MR','CR'),('M','C'))}
    result=compare(y,ids)
    end=dict(at=92000,trials=102400,slots=37530,scale=.6,order=codes,codes=codes,files={},
             totals={k:dict(by_task=v[0]) for k,v in tab.items()},
             reasons=dict(counts=tab,order=note.ENDS,transfers=trans),secondary=result)
    save(root/'forceScaleCheck105.json',end)
    with redirect_stdout(StringIO()) as out:
        note.scaled(root)
    assert '92 千轮' in out.getvalue()
    ref={}
    array=[]
    for age in calc.p.AGES:
        banks=calc.p.group(age)
        y=rng.integers(0,6,(3,len(banks),5,4096))
        array.append(y[:,[banks.index(k) for k in calc.p.TWO]])
        profile=calc.p.tables(y)
        f=f'forcePoint{age}.json'
        h=save(root/f,dict(at=age*1000,reasons=profile))
        v=dict(**profile,at=age*1000,trials=y[0].size,reference={f:h},order=note.ENDS,banks=banks)
        name=f'touchPoint{age}.json'
        ref[name]=save(root/name,v)
    one=calc.compare(y[None],ids,True)
    assert one['clusters']==37530
    many=calc.compare(np.stack(array),ids[[2,4]],False)
    body=dict(primary=one,secondary=many,inputs=ref)
    save(root/'touchFull105.json',body)
    with redirect_stdout(StringIO()) as out:
        note.touch(root)
    assert '两库四点均值' in out.getvalue()
    one['items']['B_MR_success']['pp']+=1
    save(root/'touchFull105.json',body)
    try:
        note.touch(root)
    except AssertionError:
        pass
    else:
        raise AssertionError('changed primary comparison')
    print('EXTRA_NOTE_OK')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
