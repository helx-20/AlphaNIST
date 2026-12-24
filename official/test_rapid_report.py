"""Ensure only the intended two checkpoints, parents, action fingerprints and timing enter the comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from five_banks import BANKS
from rapid_source import key,device,age,release,TRAIN,BANK,digest
from rapid_report import regular,validate,plan,random_state
from rapid_build import PREVIOUS
from steady_source import device as standard_device
from test_reach_parent import fake
from test_steady_source import reject


def test():
    p=dict(fake('growplain',72),code=PREVIOUS)
    r=dict(method='growplain',stem='SearchRapidplainS74U4000',code=TRAIN,bank=BANK,arm='control',
           parent=p['actor'],age=73000,entropy_on=1000,entropy_off=0,solver_faults=0,ticks=32000,
           model=dict(sha='A'),changes=[dict(at=32000)],first=[['2'*64]*3,['3'*64]*3],initial=['4'*64]*2,
           log='L',pilot='Z',lr=.001,training=[])
    for a in (72,74,75,77):
        reject(key,a)
        reject(age,'rapid'+str(a))
    for a in (73,76):
        for b in BANKS:
            assert device(key(a),b)==standard_device(regular(a),b)
    for bad in [dict(parent='x'),dict(age=72000),dict(entropy_off=1),dict(changes=[]),
                dict(stem='SearchGrowplainS74U4000')]:
        reject(release,73,p,dict(r,**bad))
    early=dict(release(73,p,r),receipt='Q')
    later=dict(early,age=76000,entropy_on=4000,changes=[dict(at=i*32000) for i in range(1,5)],sha='B')
    d={key(73):early,regular(73):dict(early,sha='C',pilot='P',changes=[]),key(76):later,
       regular(76):dict(later,sha='D',pilot='P',changes=later['changes'][1::2])}
    for a in (73,76):
        names,rules=plan(a)
        assert validate(a,{n:d[n] for n in names})==rules
    assert rules['shift']=={key(76):1,regular(76):-1,key(73):-1,regular(73):1}
    for row in [dict(receipt='a'),dict(first=[]),dict(entropy_on=3999),dict(changes=[]),dict(sha='C')]:
        reject(validate,76,{**d,key(76):dict(later,**row)})
    with TemporaryDirectory() as temp:
        src={}
        for name in (key(73),regular(73)):
            folder=Path(temp)/name
            folder.mkdir()
            body=dict(first=early['first'],initial=early['initial'],
                      actions=[dict(seed=s,before=['5'*64]*32,after=['6'*64]*32,actions=['7'*64]*32,
                                    update='6'*64) for s in (74,75)])
            if name==key(73):
                body['actions'][1]['before'][0]='8'*64
                body['initial']=['9'*64,body['initial'][1]]
            out=folder/'record.json'
            out.write_text(json.dumps(body))
            src[name]=(folder/'model_73000.pt',dict(d[name],initial=body['initial'],release=digest(out)))
        a,b=random_state(src)
        assert not a['initial'] and b['initial']
        assert a['first_rng'] and not b['first_rng'] and b['before']==31
        assert a['uniform'] and b['weights'] and a['slots'] and b['first_action']
    print('Rapid checkpoint, paired changes and first rollout boundary tests passed')


if __name__=='__main__':
    test()
