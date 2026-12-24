"""Check the four-refit run in its own audit directory and leave the two-refit run intact."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from rapid_build import PREVIOUS
from reach_review import files as original,OPEN_TRAIN

TRAIN='4174431483afb6dce95d91a58a3f96e4cab4c5c3'


def files(pin):
    parent=json.loads((pin/'reach.json').read_bytes())
    assert parent['source']=='growplain' and parent['age']==72000 and parent['code']==PREVIOUS
    data=original(pin)
    def change(name,*pairs):
        s=data[name].decode()
        for a,b,*count in pairs:
            assert s.count(a)==(count[0] if count else 1),(name,a,s.count(a))
            s=s.replace(a,b)
        ast.parse(s)
        data[name]=s.encode()
    change('more_state.py',(OPEN_TRAIN,TRAIN),('Search{name.capitalize()}S74U','SearchRapidplainS74U'),
           ('times=[512,1152] if n==PILOT else [64000,128000]',
            'times=[512,1024,1536,2304] if n==PILOT else [32000,64000,96000,128000]'),
           ('len(changes)==2','len(changes)==4'))
    change('more_audit.py',('==[64000,128000]','==[32000,64000,96000,128000]'),
           ('bank,ref,2,resume=origin','bank,ref,4,resume=origin'),
           ("assert Trial('growplain',74,UPDATES).seeds==SEEDS",
            """assert Trial('growplain',74,UPDATES).seeds==SEEDS
    assert Trial('growplain',74,PILOT).stem=='SearchRapidplainS74U72'
    assert Trial('growplain',74,UPDATES).stem=='SearchRapidplainS74U4000'
    assert [v.at for v in flow_paths.schedule(PILOT)]==[512,1024,1536,2304]"""))
    change('more_transfer.py',('72036','72072',2),('19036','19072'),("'reach76'","'rapid76'"))
    change('test_more_state.py',('72036','72072',7),('512 1152"','512 1024 1536 2304"'),
           ('i<=36','i<=72'),('i in (16,36)','i in (16,32,48,72)'),
           ('16000 36000','16000 32000 48000 72000'),('1152','2304',6),
           ('1500','2652',2),(" 1600')"," 2752')"),(' 36, 0, 0, 0]',' 72, 0, 0, 0]'),
           ("r['entropy_on']==36 and r['entropy_off']==0 and len(r['changes'])==2",
            "r['entropy_on']==72 and r['entropy_off']==0 and len(r['changes'])==4"),
           ('64000 128000','32000 64000 96000 128000',2),
           ('[64000,128000]','[32000,64000,96000,128000]'),
           ('two updates passed','four open updates passed'),
           ("    require_failure(lambda:ident('flowtree',73000))",
            """    require_failure(lambda:ident('growtree',73000))
    require_failure(lambda:ident('growplain',72036))
    require_failure(lambda:trace(raw.replace('SearchRapidplain','SearchGrowplain').encode(),k,72072))
    require_failure(lambda:trace(raw.replace(' 512 1024 1536 2304',' 512 2304').encode(),k,72072))
    require_failure(lambda:trace(raw.replace('FLOW_READY 1 1536','DISABLED 1 1536').encode(),k,72072))"""))
    return data


def build(dest,pin,create):
    data=files(pin)
    if create:
        dest.mkdir(exist_ok=False)
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==data
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(b).hexdigest() for k,b in data.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))
