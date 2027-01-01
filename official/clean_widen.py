"""Widen six sealed jobs before launch. Change capacity and their identifying labels only."""
from pathlib import Path
import hashlib
import json
import sys


SOURCES={
 "gsa": [
  "gsb",
  "ar2",
  "br2",
  "9ea03cdb7be49a44a48c99ab5af70130006e37456b4093ea470cca832a21755d",
  "5b1b3e0a0e5e714dcc700eefb802e4b67276ca55392332ca1fe3e5e13de1fa60"
 ],
 "gda": [
  "gdb",
  "ar4",
  "br4",
  "d1b34f123ef53dcdd3604187bdc4bf90c223ca69798efd39fc9b7f28d008ba37",
  "79695c9de3395384e180b490b5ce80b0cdb5360c478e6f050a3e3da5d19d881f"
 ],
 "bf": [
  "by",
  "bf",
  "by",
  "cc96471fe8407ebc714845cc64edd1fcb378a6808641b169e506a03869481053",
  "666866e2018ba215c756fa035956ae515b5bf910f30d2f8f3ab85f8a8f52ae7f"
 ],
 "gsf": [
  "gsy",
  "gsf",
  "gsy",
  "23dfca0457e75b2481715429408adc9162777d8f91c0722720326b1759594273",
  "63f9d5620b37173403f036afcfbc8a3a8287f9083c873e3fc756d9f3f429f346"
 ],
 "bw": [
  "bx",
  "bw",
  "bx",
  "c37a55a70963a5ec04a82d51590932361512ce85cdb7b16f6d7bcaa8720e5157",
  "b104aa3ab755848aa6b68696ecc44b32628955cef82b012b1d95487bb5639fd1"
 ],
 "gsw": [
  "gsx",
  "gsw",
  "gsx",
  "7c1da13cc6e14e4e95ebcaad69d3a160200c2cae0cc7949854cecef3280ae632",
  "c5ada239318e0099745bcdb08653c6aadbbf7fadfae71a86fcd9a3277be1f51a"
 ]
}
SIZE_FROM=384
SIZE_TO=512


def sha(data):
    return hashlib.sha256(data).hexdigest()


def transform(name,data,old,new,warm,review):
    original=data
    if not review and name in ('clean_engine.py','core/clean_engine.py'):
        before=b'\nROWS=384\n'
        assert data.count(before)==1
        data=data.replace(before,b'\nROWS=512\n')
    if review and name=='clean_review.py':
        before=b"'4096','384','262144'"
        assert data.count(before)==1
        data=data.replace(before,b"'4096','512','262144'")
    if warm and ((review and name in ('clean_review.py','clean_snapshot.py')) or name=='core/clean_ancestor.py'):
        before=("=='"+old+"'").encode()
        assert data.count(before)==1, (name,old)
        data=data.replace(before,("=='"+new+"'").encode())
    if data!=original:
        compile(data,name,'exec')
    return data


def bake(source,target,pin,old,new,warm,review,write):
    manifest='files.sha' if review else 'version.sha'
    version=(source/manifest).read_bytes()
    assert sha(version)==pin
    files={}
    changed=set()
    for line in version.decode().splitlines():
        sig,name=line.split('  ')
        assert name not in files and not Path(name).is_absolute() and '..' not in Path(name).parts
        assert (source/name).resolve().is_relative_to(source.resolve())
        data=(source/name).read_bytes()
        assert sha(data)==sig
        after=transform(name,data,old,new,warm,review)
        files[name]=after
        if after!=data:
            changed.add(name)
    expected={'clean_review.py'} if review else {'clean_engine.py','core/clean_engine.py'}
    if warm:
        expected.add('clean_snapshot.py' if review else 'core/clean_ancestor.py')
    assert changed==expected,changed
    if not review:
        assert files['clean_engine.py']==files['core/clean_engine.py']
    files[manifest]=''.join(sha(raw)+'  '+name+'\n' for name,raw in files.items()).encode()
    if write:
        target.mkdir()
        for name,raw in files.items():
            path=target/name
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as writer:
                writer.write(raw)
        assert all((target/name).read_bytes()==raw for name,raw in files.items())
    return sha(files[manifest])


def build(root,write=False):
    results={}
    for v,(w,a,b,s,t) in SOURCES.items():
        warm=a==v
        jobs=[]
        for key,src,dst,pin,test in [('clean130',v,w,s,False),('preflight155',a,b,t,True)]:
            target=root/(key+dst)
            if write:
                assert not target.exists()
            jobs.append(bake(root/(key+src),target,pin,v,w,warm,test,write))
        results[w]=dict(prior=v,manifest=jobs[0],audit=b,checker=jobs[1])
    return results


if __name__=='__main__':
    assert sys.argv[1:] in ([],['write'])
    preview=build(Path.cwd())
    if len(sys.argv)>1:
        assert build(Path.cwd(),True)==preview
    print(json.dumps(preview,sort_keys=True))
