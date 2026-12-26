"""Keep the selected fork rule intact when moving from the 72k to the 76k parent."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from action_parent import validate
from sprint_gate import decision
from action_review import revision
from action_build import make as prior,seal as first,name
from renew_build import RECEIPT, encode
from reach_build import manifest


def make(repo,content,selected,rev):
    parent=json.loads(content)
    cfg=validate(parent)
    assert parent['code']==rev and parent['gate']==sha256(encode(selected)).hexdigest()
    assert parent['fit']==selected['scorer'] and parent['limit']==selected['limit'] and parent['age_floor']==selected['age']
    tag=parent['method']
    data,source=prior(repo,selected,tag)
    original=data['reach.json']
    assert sha256(original).hexdigest()==RECEIPT
    assert json.loads(original)['actor']==parent['previous']
    data['action_parent.py']=(repo/'official'/'action_parent.py').read_bytes()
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
         ('from reach_parent import validate,','from action_parent import validate\nfrom reach_parent import '),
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
    for k,v in data.items():
        if k.endswith('.py'):
            ast.parse(v.decode(),filename=k)
    fresh=manifest(data)
    assert {k for k,x in source['sha'].items() if fresh[k]!=x}=={
        'reach.json','more_plan.py','pool_schedule.py','pool_runtime.py','search_trial.py',
        'flow_fit.py','grow_source.py','renew_rank.py'}
    assert set(fresh)-set(source['sha'])=={'action_parent.py','score_origin.json'}
    return data,dict(base=sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),anchors=current,
                     origin=RECEIPT,tag=tag,rule='price',ranking=source['ranking'],shared=source['shared'],bonus=source['bonus'],limit=parent['limit'],age=parent['age_floor'],scorer=parent['fit'],sha=fresh)


def seal(repo,dest,create):
    tag=name(dest,80)
    pin=Path(f'renew76{tag}v1')
    first(repo,pin,False)
    selected=decision(repo/'official')
    rev=revision(repo,pin)
    content=(repo/'official'/f'{tag}Parent76.json').read_bytes()
    assert json.loads(content)['method']==tag
    data,report=make(repo,content,selected,rev)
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
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(seal(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
