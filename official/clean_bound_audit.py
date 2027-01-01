"""Bind the larger-buffer run to its own audit scripts without changing any other gate."""
from pathlib import Path
import hashlib
import sys


def sha(b):
    return hashlib.sha256(b).hexdigest()


def bind(root, version, rows):
    assert version.isalpha() and version.islower() and rows in (448,512,576,640,768)
    pin={'preflight155b':'e307a56a955b26d54881e809dc860ea6f18795739b6f00c19550e97a7b85cc55',
         'phase157a':'8e7b2d1543fd39b7288903b44019d024874f3940d26dea9737c597ff7dbd0118'}
    records={}
    for old,new in [('twentyAudit153','twentyAudit194'+version),
                    ('preflight155b','preflight155'+version),('phase157a','phase157'+version)]:
        src=root/old
        if old in pin:
            raw=(src/'files.sha').read_bytes()
            assert sha(raw)==pin[old]
            names={name:h for h,name in (x.split('  ') for x in raw.decode().splitlines())}
        else:
            names={'clean_review.py':'fbaa3cd47b35f0ebf66579dcb8d75a16d82d0249ed798b934507225fd98b2079',
                   'twenty_review.py':'f8b6fe05729a19e45c07ad0e01ca1fcdf59650e6e3b6c3fe1ba95c2a98b94d14'}
        target=root/new
        target.mkdir()
        result=[]
        for name,h in names.items():
            data=(src/name).read_bytes()
            assert sha(data)==h and Path(name).name==name
            if name=='clean_review.py':
                assert data.count(b"'4096','384','262144'")==1
                data=data.replace(b"'4096','384','262144'",f"'4096','{rows}','262144'".encode())
            if name=='clean_phase.py':
                assert data.count(b')gGrowplainS80U')==1
                data=data.replace(b')gGrowplainS80U',f'){version}GrowplainS80U'.encode())
            compile(data,name,'exec')
            (target/name).write_bytes(data)
            result.append(sha(data)+'  '+name+'\n')
        body=''.join(result).encode()
        (target/'files.sha').write_bytes(body)
        records[new]=sha(body)
    return records


if __name__=='__main__':
    for name,h in bind(Path('.'),sys.argv[1],int(sys.argv[2])).items():
        print(name,h)
