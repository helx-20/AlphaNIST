"""The generated code must differ only in the data source, independent indices and audit."""
import tempfile
from pathlib import Path
from make_balance_dense import inputs,build,configure,PIN
import json


def test():
    d=inputs()
    generated=configure(d)
    a=json.loads(d['dense97deepbag.json'])
    assert a['tag']=='deepbag' and a['extra']==7
    assert a['table'].encode() in generated['balance_stats.py']
    assert b'law=tables(target)[\'deepbag\']' in generated['balance_meter.py']
    assert b'TABLES[2]' in generated['balance_gram.py']
    for key in ('balance_pool.py','balance_feature.py','dense_meter.py','dense_bag.py'):
        assert d[key]==generated[key]
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp).resolve()/'compiled'
        assert build(p,'make')==build(p,'check')
        for k in PIN:
            f=p/k
            f.write_bytes(d[k]+b' ')
            try:
                build(p,'check')
            except AssertionError:
                pass
            else:
                raise AssertionError(k)
            f.write_bytes(generated[k])
    print('joint D laws and proof seals OK')


if __name__=='__main__':
    test()
