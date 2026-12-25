"""Matched 72k and 76k schedules. Accept only the evaluated gate and one immutable probability vector."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from fixed_draw import TAGS,admitted
from fixed_parent import validate
from fixed_gate import validate as gate_from_measurements
from sprint_build import make as base,edit
from sprint_gate import decision
from renew_build import RECEIPT,encode
from reach_build import manifest

REPO=Path(__file__).resolve().parents[1]
SPRINT='1c847d940007ec7b6ff06e7c61cbf540a9545421173c2f3d6062a511bc1d12b5'
GATE='fixedGate80.json'


def receipt(tag):
    assert tag in TAGS
    return f'{tag}Parent76.json'


def revision(repo,name):
    assert name in (GATE,*map(receipt,TAGS))
    def get(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    path='official/'+name
    rev,=get('log','--format=%H','--diff-filter=A','--',path).decode().splitlines()
    assert re.fullmatch('[0-9a-f]{40}',rev)
    assert get('show',rev+':'+path)==(repo/path).read_bytes()
    return rev


def advance(repo,data,tag,content,rev,locked):
    parent=json.loads(content)
    cfg=validate(parent)
    assert parent['tag']==tag and parent['code']==rev and parent['gate']==locked
    original=data['reach.json']
    assert sha256(original).hexdigest()==RECEIPT
    assert parent['previous']==json.loads(original)['actor']
    data['fixed_parent.py']=(repo/'official'/'fixed_parent.py').read_bytes()
    data['score_origin.json']=original
    data['reach.json']=content
    current=sha256(content).hexdigest()
    def edit(name,*changes):
        s=data[name].decode()
        for a,b,*n in changes:
            assert s.count(a)==(n[0] if n else 1),(name,a,s.count(a))
            s=s.replace(a,b)
        data[name]=s.encode()
    edit('more_plan.py',
         ('from reach_parent import validate,','from fixed_parent import validate\nfrom reach_parent import '),
         (RECEIPT,current),("assert RECEIPT['source']=='growplain'","assert RECEIPT['source']=='growtree'"),
         ('(74,75)','(76,77)'),('range(73000,76001,1000)','range(77000,80001,1000)'))
    edit('pool_schedule.py',('72k state','76k state'),('72001','76001'),('72000','76000'),
         ('13369475072',str(cfg['count']),2),('1440020',str(cfg['steps']),2))
    edit('pool_runtime.py',('72k state','76k state'))
    edit('search_trial.py',('72,000','76,000'),('==72001','==76001'),('self.first==74','self.first==76'))
    edit('flow_fit.py',('SEED+576000+cohort.at',f"SEED+{cfg['offset']}+cohort.at",2))
    edit('grow_source.py',('72000','76000',2),('13369475072',str(cfg['count'])),('1440020',str(cfg['steps'])),
         ("entry['source']=='growplain'","entry['source']=='growtree'"),("    mode='control'","    mode='tree'"),
         ('(72,73)','(74,75)'))
    # The frozen scoring network still uses its own 72k feature encoder. The reset
    # hook, current observation, action distribution and critic come from the 76k run.
    edit('renew_rank.py',
         ("        for k in ('risk','actor'):",f"""        import json
        from refresh_fit import signature
        src=Path(__file__).with_name('score_origin.json')
        assert digest(src)=='{RECEIPT}'
        origin=json.loads(src.read_bytes())
        assert origin['actor']==RECEIPT['previous']
        assert signature(model)==RECEIPT['model']
        assert signature(self.params['model'])==origin['model']
        for k in ('risk','actor'):"""),
         ("center[k]==self.params[k]==RECEIPT[k]","center[k]==self.params[k]==origin[k]"),
         ("self.params['law']==RECEIPT['table']","self.params['law']==origin['table']"),
         ("        assert all(torch.equal(self.params['model'][k].cpu(),v.cpu()) for k,v in model.items())",
          "        event('PRICE_ORIGIN',origin['model'],RECEIPT['model'],origin['table'],RECEIPT['table'])"))

    return current


def pair_code(repo,tag,selected,gate,content=None,rev=None):
    assert tag in TAGS and (content is None)==(rev is None)
    assert sha256(encode(selected)).hexdigest()==SPRINT
    proof=admitted(gate)
    data,source=base(repo,selected)
    assert source['age']==gate['age_floor'] and source['limit']==gate['split_limit']
    assert source['scorer']==gate['fit']
    assert 'fixed.json' not in data and 'fixed_draw.py' not in data
    data['fixed.json']=(json.dumps(gate,indent=1,allow_nan=False)+'\n').encode()
    data['fixed_draw.py']=(repo/'official'/'fixed_draw.py').read_bytes()
    locked=sha256(data['fixed.json']).hexdigest()
    if content is not None:
        anchors=advance(repo,data,tag,content,rev,locked)
    else:
        anchors=RECEIPT
        # Authenticate the old law in both donor histories before using the frozen candidate.
        edit(data,'grow_source.py',("    for seed,sha in zip((72,73)", """    from more_plan import RECEIPT
    from pool_catalog import prior_score_table
    p,q=prior_score_table(bank['cells'],risk['scores'])
    assert fingerprint([p,q])==RECEIPT['table']!=entry['table']
    assert fingerprint([(p/q).float()])==RECEIPT['ratio']!=entry['ratio']
    for seed,sha in zip((72,73)"""))
    edit(data,'more_plan.py',('TABLE=RECEIPT["table"]\nRATIO=RECEIPT["ratio"]\nPARENTS={NAME:RECEIPT}',
          f"""from fixed_draw import certificate
GATE='{locked}'
FIXED=certificate(Path(__file__).parent,GATE)
TABLE=FIXED["table"]
RATIO=FIXED["ratio"]
PARENTS={{NAME:dict(RECEIPT,table=TABLE,ratio=RATIO)}}"""))
    edit(data,'pool_catalog.py',('def score_table(cells,risk):',
         'from fixed_draw import score_table\n\n\ndef prior_score_table(cells,risk):'))
    edit(data,'flow_hook.py',('        tv=self.draw.change(tick,z[\'scores\'])',
         """        from fixed_draw import observe_refit
        tv,cached,left=observe_refit(self.draw,tick,z['scores'])
        event('FIXED_BUFFER',self.rank,tick,self.draw.total,left,cached)"""))
    edit(data,'flow_draw.py',('        result=super().audit()',
         """        result=super().audit()
        result['remaining_uniforms']=self.buffer.detach().cpu().clone()"""))
    edit(data,'renew_plan.py',("TAG='sprint'",f"TAG='{tag}'\nSHADOW={tag==TAGS[0]}"))
    edit(data,'renew_split.py',('    n=min(wish,len(renewed)//2)',
         """    from renew_plan import SHADOW
    n=0 if SHADOW else min(wish,len(renewed)//2)"""))
    assert json.loads(data['reach.json'])['age']==(72000 if content is None else 76000)
    if content is not None:
        assert all(json.loads(content)[k]==proof[k] for k in proof)
    for k,v in data.items():
        if k.endswith('.py'):
            ast.parse(v.decode(),filename=k)
    fresh=manifest(data)
    assert {k for k,h in source['sha'].items() if fresh[k]!=h}=={
        'grow_source.py','more_plan.py','pool_catalog.py','flow_hook.py','flow_draw.py','renew_plan.py','renew_split.py',
        *(() if content is None else ('reach.json','pool_schedule.py','search_trial.py',
                                      'pool_runtime.py','renew_rank.py','flow_fit.py'))}
    assert set(fresh)-set(source['sha'])=={'fixed_draw.py','fixed.json',
                 *(() if content is None else ('score_origin.json','fixed_parent.py'))}
    return data,dict(anchors=anchors,origin=RECEIPT,gate=locked,tag=tag,rule='price',age=source['age'],
                     limit=source['limit'],scorer=source['scorer'],shadow=tag==TAGS[0],
                     selected=gate['selected'],pins=proof,sha=fresh)


def seal(repo,dest,tag,end,create):
    assert tag in TAGS and end in (76,80)
    folder=repo/'official'
    gate=gate_from_measurements(folder)
    rev=revision(repo,GATE)
    extra=() if end==76 else ((folder/receipt(tag)).read_bytes(),rev)
    data,report=pair_code(repo,tag,decision(folder),gate,*extra)
    assert data['fixed.json']==(folder/GATE).read_bytes()
    if end==80:
        assert rev!=revision(repo,receipt(tag))
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return report


if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[-1] in ('create','check')
    result=seal(REPO,Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]=='create')
    print(json.dumps(result,indent=2))
