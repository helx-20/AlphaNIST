"""Restart a single open risk-only policy for 1,000 entropy-free updates, preserving its table."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from reach_build import files as resume,BASE,manifest
from reach_parent import validate
from reach_review import SOURCES,OPEN_TRAIN

ADD={
    'cool_state.py':'a6d20efc15123fdf3da4782cafd750a3ff214966b78f82f0c41e0b383a220cf3',
    'cool_audit.py':'d5d61942c5bc1f85b2e93da5dc7570547543644e5718b76d0b9a11dca1ca7f70',
    'cool_release.py':'858d561e93ad7a8811966cf7ddea1223868bc1927ad58ce60da1c887ea367a2c',
    'grow_audit.py':'b355056ea6093f3d39ad1b546752b1df99553fab858cb793efa43fdd2df6c59f',
    **{k:SOURCES[k] for k in ('grow_state.py','flow_proof.py','global_audit.py','global_replay.py','pool_publish.py')}
}


def files(repo,content,commit):
    record=json.loads(content)
    cfg=validate(record)
    age,first=cfg['age'],cfg['first']
    assert age>=76000 and record['source']=='growplain' and record['code']==OPEN_TRAIN
    assert re.fullmatch('[0-9a-f]{40}',commit)
    data,stamp=resume(repo,content)
    for name,want in ADD.items():
        assert name not in data
        raw=(repo/'official'/name).read_bytes()
        assert sha256(raw).hexdigest()==want
        data[name]=raw
    def change(name,*pairs):
        s=data[name].decode()
        for old,new,*num in pairs:
            assert s.count(old)==(num[0] if num else 1),(name,old,s.count(old))
            s=s.replace(old,new)
        ast.parse(s)
        data[name]=s.encode()
    end=age+1000
    kind='close'+str(end//1000)
    change('more_plan.py',('REFERENCE,PILOT,OPEN_UPDATES as UPDATES','REFERENCE\nPILOT=40\nUPDATES=1000'),
           (f'AGES=tuple(range({end},{age+4001},1000))',f'AGES=({end},)'))
    change('search_trial.py',('self.updates in (36,4000)','self.updates in (40,1000)'),
           ("return .006 if self.name in ('reference','repeat','growplain','growtree') else 0.",'return 0.'))
    change('pool_schedule.py',('OPEN={36:36,4000:4000}','OPEN={40:0,1000:0}'),
           ('alg.entropy_coef==trial.entropy==.006','alg.entropy_coef==trial.entropy==0.'),
           ('trial.updates==36','trial.updates==40'))
    change('flow_hook.py',('trial.entropy==.006','trial.entropy==0.'),
           ('self.cohorts=schedule(trial.updates)','self.cohorts=[]'),
           ('assert self.index==2 and self.draw.at==[c.at for c in self.cohorts]',
            'assert self.index==0 and not self.draw.at and not self.draw.order'),
           ('assert self.observed==(1 if self.net is not None else -1)','assert self.observed==-1 and self.net is None'),
           ('assert self.draw.at[-1]==self.draw.tick and self.draw.order[-1]==self.draw.total\n'
            '        assert not torch.count_nonzero(self.draw.draws[-1])',
            'assert self.draw.total>4096 and len(self.draw.tables)==1'))
    original=data['cool_state.py'].decode()
    i=original.index('TRAIN=')
    j=original.index('def cut(',i)
    cfg=f"""TRAIN='{commit}'
ALL_BASE={{'{kind}':{age}}}
MATCH_ENTROPY={{}}


def spec(kind,n):
    assert n in (40,1000) and kind=='{kind}'
    base=ALL_BASE[kind]
    entry=PARENTS['growplain']
    assert entry['age']==base and entry['entropy_on']==4000 and entry['entropy_off']==0
    return f'SearchGrowplainS{first}U{{n}}','growplain',({first},{first+1}),base,entry


"""
    change('cool_state.py',(original[i:j],cfg),
           ('Audit single-table continuation from 54k or 58k, with the specified entropy bonus.',
            'Audit the entropy-free finish and its original risk and optimizer state.'),
           ("commit=LAG if kind=='lagclose' else MATCH if kind in MATCH_ENTROPY else TRAIN",'commit=TRAIN'),
           ('if base==58000:',f'if base=={age}:',3))
    change('cool_audit.py',('if base==58000:',f'if base=={age}:'))
    change('cool_release.py',("study='match65' if kind in MATCH_ENTROPY or kind=='lagclose' else 'cool65'",
                             "study='plateau"+str(end//1000)+"'"))
    return data,stamp


def build(repo,dest,content,commit,create):
    data,stamp=files(repo,content,commit)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=stamp,anchors=sha256(content).hexdigest(),code=commit,sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[4] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),Path(sys.argv[2]).read_bytes(),
                           sys.argv[3],sys.argv[4]=='create'),indent=2))
