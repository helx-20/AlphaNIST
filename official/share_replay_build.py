"""Build a read-only verifier without changing any of the earlier training or audit programs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

SOURCES={
    'global_audit.py':'beaec42693ad5a6c165cff781e8a874a0df7e52004e1c10ca114e18df22d91c8',
    'global_replay.py':'1be6c96b8456a9b129b48a82d7ebcdf3ea04a3331286c377d6fdcfad24d2c189',
    'flow_proof.py':'dacae7be2de4d833e5cae332ba15425fcfff18991b52fa45118ebcbfe1fcfa83',
    'catalog_proof.py':'f68ee8af1c3e3fd560d4aca37a969a07ebf184d4db0e9f6c3d7fe33e8daaf009',
    'replica_stream.py':'d7c8e3cf7d4ef7ff59f81bef8cd13323a75d37b108f3a6e6f1ccd8fae7890673'}
HERE=Path(__file__).resolve().parent


def files(folder):
    source={}
    for k,h in SOURCES.items():
        b=(folder/k).read_bytes()
        assert sha256(b).hexdigest()==h,k
        source[k]=b.decode()

    def patch(k,x,y):
        assert source[k].count(x)==1,(k,x)
        source[k]=source[k].replace(x,y)

    patch('global_audit.py','    cause=SAFETY',"""    from share_spec import SHARES
    if trial.name in SHARES:
        law=SHARES[trial.name]
        expected.update(global_mass=law[0],shares=law)
    cause=SAFETY""")
    patch('global_audit.py',"    if trial.name in ('flowplain','flowtree'):",
          "    from share_spec import SHARES\n    if trial.name in SHARES:")
    patch('global_replay.py','    q=.5/SIZE+.5*risk/risk.sum()',
          """    a=d['proposal']['global_mass']
    assert a in (0.,.125,.25,.5)
    q=(1-a)/SIZE+a*risk/risk.sum()""")
    patch('flow_proof.py',"p,r=score_table(bank['cells'],after)",
          "p,r=score_table(bank['cells'],after,len(q)+1)")
    patch('replica_stream.py','from replica_choice import check,CONTROL,ORDER,SMOKE,SEED_PAIRS',
          'from share_spec import CONTROL,ORDER')
    # Only import these routines as a library. Drop earlier command-line entry points.
    for k,mark in [('global_audit.py','\ndef pair('),('replica_stream.py','\ndef run(')]:
        assert source[k].count(mark)==1
        source[k]=source[k].split(mark)[0].rstrip()+'\n'
    source['share_pair.py']=source.pop('replica_stream.py')
    for k,s in source.items():
        ast.parse(s,filename=k)
    return {k:s.encode() for k,s in source.items()}


def build(dest,create,folder=HERE):
    data=files(folder)
    if create:
        dest.mkdir(exist_ok=False)
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==data
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in data.items()}


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
