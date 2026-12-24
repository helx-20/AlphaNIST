"""Build an isolated continuation of the exact source used for adaptive updates 54k to 59k."""
import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

BASE='b3f5ff27c2cabbcc0d8ae71b54e0654a78afa540'
STAMP='896cb07f3ca2535d4aed8e1416ea22f59f71056b926551dbff50e2fbdcb4065c'


def hashes(data):
    return {k:hashlib.sha256(v).hexdigest() for k,v in sorted(data.items())}


def original(repo):
    raw=subprocess.check_output(['git','archive',BASE+':official','--','*.py'],cwd=repo)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        data={m.name:archive.extractfile(m).read() for m in archive if m.isfile()}
    assert len(data)==475 and hashlib.sha256(json.dumps(hashes(data),sort_keys=True).encode()).hexdigest()==STAMP
    return data


def launch(src):
    def swap(a,b,n=1):
        nonlocal src
        assert src.count(a)==n,(a,src.count(a))
        src=src.replace(a,b)
    src='"""Run the restored adaptive sampler on a new simulator with a final entropy switch."""\n'+src[src.index('import hashlib'):]
    swap('from five_banks import BANKS,OFFICIAL','from five_banks import BANKS\nfrom span_restore import PARENT as OFFICIAL,START_LR,SEEDS,bind,schedule,stem')
    swap('START_LR=5.0625003495952114e-5\n','')
    swap('1080020','1180020',2)
    swap('8650883072','9961603072',2)
    swap('(68,69,978,979) and runner.current_learning_iteration==54001','SEEDS and runner.current_learning_iteration==59001')
    swap("assert folder.parent.name=='adaptive58' and folder.is_dir()", """n=int(os.environ['NIST_LONG_UPDATES'])
    assert folder.is_dir() and folder.parent.name=='adaptive67' and folder.name==stem(n)
    assert os.environ['NIST_CONTINUE'].endswith('/model_59000.pt')""")
    swap('        finish=install(runner,factor)',"""        bind(runner,Path(os.environ['NIST_CONTINUE']))
        complete=schedule(runner.alg,n,int(runner.env.unwrapped.cfg.seed))
        finish=install(runner,factor)""")
    swap('        return finish\n',"""        def end():
            finish()
            complete()
        return end
""")
    ast.parse(src)
    return src.encode()


def files(repo):
    data=original(repo)
    assert 'span_launch.py' not in data and 'span_restore.py' not in data
    data['span_launch.py']=launch(data['adaptive_launch.py'].decode())
    data['span_restore.py']=(repo/'official'/'span_restore.py').read_bytes()
    return data


def build(repo,dest,create):
    data=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,v in data.items():
            with (dest/k).open('xb') as f:
                f.write(v)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,stamp=STAMP,sha=hashes(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
