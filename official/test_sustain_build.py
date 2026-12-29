"""Exercise both follow-on jobs using synthetic releases in memory only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from hashlib import sha256
import sustain_build as b
from sustain_parent import validate,ARMS,DATA,CODE


def build_case(tag,tmp):
    parent,use=ARMS[tag]
    source='Backmild' if use else 'Mildbag'
    d=json.loads((b.HERE/('next97'+source.lower()+'88.json')).read_bytes())
    d.update(code=CODE,dataset=parent,job=parent.capitalize()+'GrowplainS80U4000')
    for n,field in ((36,'pilot'),(4000,'audit')):
        r=json.loads((b.HERE/f'{source}GrowplainS80U{n}.json').read_bytes())
        r.update(code=CODE,stem=parent.capitalize()+'GrowplainS80U'+str(n))
        r['reference'].update(dataset='mildbag',copies=DATA)
        if use:
            r['reference']['recovery']=parent
        data=json.dumps(r).encode()
        d[field]=sha256(data).hexdigest()
        (tmp/(r['stem']+'.json')).write_bytes(data)
    f=tmp/('next97'+parent+'88.json')
    f.write_text(json.dumps(d))
    assert validate(d)['first']==82
    with patch.object(b,'HERE',tmp), patch.object(b.subprocess,'check_output',
            side_effect=lambda cmd:(tmp/Path(cmd[-1]).name).read_bytes()):
        train,audit=b.files(tag,'1'*40)
        assert ('return_index.py' in train)==use
        assert 'lead_check.py' in audit and 'lead_index.py' in train
        assert ('return_check.py' in audit)==use
        assert sha256(train['starts.json']).hexdigest()==DATA
        for k,v in {**train,**audit}.items():
            if k.endswith('.py'):
                compile(v,k,'exec')
        assert b"'sustwide':82" in train['restart_initial.py']
        for k,value in (('actor','1'*64),('pilot','2'*64),('audit','3'*64),('risk','4'*64),
                        ('code','5'*40),('age',88001),('bank','6'*64),('lr',.00451234),('records',['7'*64,'8'*64])):
            f.write_text(json.dumps({**d,k:value}))
            try:
                b.files(tag,'1'*40)
            except AssertionError:
                continue
            raise AssertionError(k)


def test_build():
    with TemporaryDirectory() as td:
        t=Path(td)
        for item in ('sustain_parent.py','sustain_build.py','SUSTAIN_CN.md','dense97mildbag.json','dense_build.py'):
            (t/item).write_bytes((b.HERE/item).read_bytes())
        for tag in ARMS:
            build_case(tag,t)
    print('Two synthetic 88k continuation builds and 18 mismatched inputs OK')


if __name__=='__main__':
    test_build()
