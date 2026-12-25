"""Boundaries for a 76k net-savings continuation. No simulator or policy selection."""
import copy
import json
from pathlib import Path
from price_parent import validate,TRAIN,TAG,ORIGIN
from price_resume import make

def test():
    repo=Path(__file__).resolve().parents[1]
    path=repo/'official'/'priceParent76.json'
    p=json.loads((repo/'official'/'reachgrowplain76.json').read_bytes())
    p.update(source='growtree',job=TAG,code=TRAIN)
    content=path.read_bytes() if path.exists() else json.dumps(p).encode()
    z=json.loads(content)
    assert validate(z)['age']==76000
    b,s=make(repo,content)
    assert json.loads(b['score_origin.json'])['actor']==ORIGIN
    assert b"assert signature(self.params['model'])==origin['model']" in b['renew_rank.py']
    assert b"assert signature(model)==RECEIPT['model']" in b['renew_rank.py']
    assert b'89.64052278119091*pred[:,1]' in b['renew_rank.py']
    assert b"mode='tree'" in b['grow_source.py']
    assert b'SEEDS=(76,77)' in b['more_plan.py']
    assert b'SEED+704000+cohort.at' in b['flow_fit.py']
    for k,v in [('age',72000),('code','a'*40),('source','growplain'),('job','SearchGrowtreeS74U4000'),
                ('steps',1520019),('count',0),('previous','a'*64),('records',['8'*64]*2),('at',64000),
                ('seeds',[76,77]),('entropy_off',1)]:
        bad=copy.deepcopy(z)
        bad[k]=v
        try:
            validate(bad)
        except AssertionError:
            continue
        raise AssertionError(k)
    print('PRICE_CONTINUATION_OK',path.exists(),s['anchors'][:8])


if __name__=='__main__':
    test()
