"""Reuse the original four-way balance experiment, with the registered D lookup and new seeds."""
from hashlib import sha256
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PIN={
    'balance_meter.py':'2dc93f61cb292c780b3d631e72cc41643cc004d22ee911fe804ce93792c8f461',
    'balance_meter_entry.py':'faea5fa48f1cb8ffeb011c496a4f889ada67a323cea985c37df020f2eabb942b',
    'balance_gram.py':'e427556024c3d2de8a6f53cc2a48bb3e17df4e800b1253737d87cd3f376f1547',
    'balance_stats.py':'9b13608b50d0b77fa48cd500384f50fe23738e474f459c072c998f2f04156c13',
    'dense97deepbag.json':'3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d',
}
ADDITIONS=('balance_feature.py','balance_pool.py','dense_gram.py','dense_meter.py','dense_meter_stats.py',
           'dense_bag.py','dense97mildbag.json','test_balance_pool.py','test_balance_feature.py',
           'test_balance_meter.py','test_balance_gram.py','test_balance_stats.py','BALANCE_DENSE_CN.md',
           'BALANCE_POOL_CN.md')


def inputs():
    data={k:(HERE/k).read_bytes() for k in (*PIN,*ADDITIONS)}
    for k,h in PIN.items():
        assert sha256(data[k]).hexdigest()==h
    return data


def configure(data):
    out=data.copy()
    def change(f,*keys):
        body=out[f].decode()
        for a,b in keys:
            assert body.count(a)==1,(f,a)
            body=body.replace(a,b)
        compile(body,f,'exec')
        out[f]=body.encode()
    change('balance_meter.py',
           ("law=tables(target)['plain']","law=tables(target)['deepbag']"),
           ('973000,973002','979000,979002'),('974000,974096','980000,980096'))
    change('balance_meter_entry.py',('Group97','Joint97'))
    change('balance_gram.py',('Group97','Joint97'),('TABLES[0]','TABLES[2]'),
           ('raw_log=digest(log)','raw_log=digest(log),table=TABLES[2]'))
    change('balance_stats.py',('SEED=97849','SEED=980096'),('974000,974096','980000,980096'),
           ("    rows=data['rows']","    assert data['table']=='0a27bc6136f3f12bb8d210e9a23fe91888249f16773c45c5966469c6597695d8'\n    rows=data['rows']"))
    assert set(k for k in out if data[k]!=out[k])==set(PIN)-{'dense97deepbag.json'}
    return out


def build(folder,mode):
    assert mode in ('make','check')
    out=configure(inputs())
    sizes=['%s  %s\n'%(sha256(out[k]).hexdigest(),k) for k in sorted(out)]
    manifest=''.join(sizes).encode()
    out['source.sha']=manifest
    if mode=='make':
        folder.mkdir(exist_ok=False)
        for k,v in out.items():
            with (folder/k).open('xb') as dst:
                dst.write(v)
    assert folder.resolve()==folder.absolute()
    for k,v in out.items():
        p=folder/k
        assert not p.is_symlink() and p.read_bytes()==v
    assert not set(p.name for p in folder.iterdir())-set(out)-{'__pycache__'}
    return sha256(manifest).hexdigest()


if __name__=='__main__':
    mode,folder=sys.argv[1:]
    print(build(Path(folder),mode))
