"""Exercise the new arm against real earlier trajectories with synthetic control marks."""
from pathlib import Path
from copy import deepcopy
import json
import torch
from opposed_panel import ARMS,AGES,REF,NEW,PRIOR,HERE,label,validate,verify
from opposed_scale import CELLS,STAGES,metadata,spec,STD,MULT
import opposed_source as src


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid input accepted')


def test():
    old=json.loads((HERE/PRIOR).read_bytes())
    verify(old)
    prev=None
    for a in AGES:
        stage=str(a)
        key,=STAGES[stage]
        assert metadata(stage).name==f'opposedScale{a}.json'
        n=label(NEW,a)
        assert CELLS[key]==n and src.parse(n)==(72 if a<=76 else 76,NEW,a)
        reject(src.parse,n.replace('n76','n80') if a<=76 else n.replace('n80','n76'))
        train={label(m,a):deepcopy(old['training'][label(m,a)]) for m in REF}
        train[n]=dict(deepcopy(train[label('sprint',a)]),sha='1'*64)
        if a>76:
            train[n].update(parent='1'*64,receipt='2'*64,sha='3'*64)
        validate(a,train,prev)
        for k,v in [('age',0),('gate',''),('fit',''),('limit',39),('center',''),('parent',''),
                    ('first',[]),('receipt',train[label('plain',a)]['receipt'] if a>76 else ''),
                    ('sha',train[label('sprint',a)]['sha']),('entropy_off',1),('changes',[dict(at=0)])]:
            reject(validate,a,{**train,n:dict(train[n],**{k:v})},prev)
        if a==76:
            prev={'totals':{k:{'sha':v['sha']} for k,v in train.items()}}
        sd=torch.arange(1,9,dtype=torch.float32)
        s={STD:sd.clone(),'w':torch.eye(4)}
        out=spec(key,s,train[n]['sha'])
        assert out['diagnostic']==dict(key=key,name=n,source=train[n]['sha'],multiplier=0.6)
        v=out['actor_state_dict']
        assert torch.equal(v[STD],sd*MULT) and torch.equal(v['w'],s['w']) and torch.equal(s[STD],sd)
        assert all(v[t].data_ptr()!=s[t].data_ptr() for t in v)
        reject(spec,key,{**s,STD:-sd},'')
    print('OPPOSED_PANEL all 8 ages, distinct lineages, 104 rejections and independent scale clones')


if __name__=='__main__':
    test()
