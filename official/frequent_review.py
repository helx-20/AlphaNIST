"""Build an isolated audit tree from the matched 64k continuation's strict checks."""
import ast
from hashlib import sha256
from pathlib import Path
import sys

TRAIN='4eaffd7023ea6617022c63cf9dbe442eed5890fc'
OLD='634aa3e23c6847ffd86af435f74481d8f0fc14e2'


def files(folder):
    def patch(name,*edits):
        body=(folder/(name+'.py')).read_text()
        for a,b,*count in edits:
            assert body.count(a)==(count[0] if count else 1),(name,a,body.count(a))
            body=body.replace(a,b)
        ast.parse(body)
        return body.encode()
    state=patch('more_state',(OLD,TRAIN),
                ('assert name in PARENTS',"assert name=='growplain' and name in PARENTS"),
                ('Search{name.capitalize()}','SearchFrequentplain'),
                ('[512,1024] if n==PILOT else [64000,128000]',
                 '[512,1024,1536,2048] if n==PILOT else [32000,64000,96000,128000]'),
                ('len(changes)==2','len(changes)==4'),('cutover=24','cutover=64'),
                ('from more_plan import AGES,PARENTS,PILOT,REFERENCE,UPDATES',
                 'from more_plan import AGES,PARENTS,REFERENCE,UPDATES\nPILOT=72'))
    audit=patch('more_audit',('both classifier updates','all four classifier updates'),
                ('from more_state import','from frequent_state import'),
                ('==[64000,128000]','==[32000,64000,96000,128000]'),
                ('bank,ref,2,resume=origin','bank,ref,4,resume=origin'),
                ('assert Trial(\'growplain\',70,UPDATES).seeds==SEEDS',
                 """assert Trial('growplain',70,UPDATES).seeds==SEEDS
    assert Trial('growplain',70,PILOT).stem=='SearchFrequentplainS70U72'
    assert more_plan.PILOT==PILOT and [v.at for v in flow_paths.schedule(PILOT)]==[512,1024,1536,2048]"""))
    transfer=patch('more_transfer',('from more_state import','from frequent_state import'),
                   ('64036','64072',2),('11036','11072'),("'more69'","'freq68'"))
    test=patch('test_more_state',('from more_state import','from frequent_state import'),
               ('64036','64072',7),('512 1024"','512 1024 1536 2048"'),
               ('i<=24','i<=64'),('i in (16,32)','i in (16,32,48,64)'),
               ('16000 32000','16000 32000 48000 64000'),('1152','2304',5),
               ('1500','2652',2),(' 1600\')',' 2752\')'),(' 36, 0, 0, 0]',' 72, 0, 0, 0]'),
               ('for k,entry in PARENTS.items():',"for k,entry in [('growplain',PARENTS['growplain'])]:"),
               ("r['entropy_on']==24 and r['entropy_off']==12 and len(r['changes'])==2",
                "r['entropy_on']==64 and r['entropy_off']==8 and len(r['changes'])==4"),
               ('POOL_UPDATE 70 25','POOL_UPDATE 70 65',2),
               (" 64000 128000\""," 32000 64000 96000 128000\""),
               ('[64000,128000]','[32000,64000,96000,128000]'),
               ('extension summaries, negative checks and two updates passed',
                '1k interval, negative checks and four updates passed'),
               ("    require_failure(lambda:ident('flowtree',65000))",
                """    require_failure(lambda:ident('growtree',65000))
    require_failure(lambda:ident('growplain',64036))
    require_failure(lambda:trace(raw.replace('SearchFrequentplain','SearchGrowplain').encode(),k,64072))
    require_failure(lambda:trace(raw.replace(' 512 1024 1536 2048',' 512 1024').encode(),k,64072))
    require_failure(lambda:trace(raw.replace('FLOW_READY 1 1536','DISABLED 1 1536').encode(),k,64072))"""))
    data={'frequent_state.py':state,'frequent_audit.py':audit,'frequent_transfer.py':transfer,
          'test_frequent_state.py':test}
    for k in ['flow_proof','global_audit','global_replay','pool_publish']:
        data[k+'.py']=patch(k)
    return data


def create(folder,dest,write):
    bodies=files(folder)
    if write:
        dest.mkdir(exist_ok=False)
        for k,v in bodies.items():
            with (dest/k).open('xb') as f:
                f.write(v)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==bodies
    return ''.join(sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(bodies.items()))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(create(Path(__file__).resolve().parent,Path(sys.argv[1]),sys.argv[2]=='create'),end='')
