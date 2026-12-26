"""Synthetic parent and split identities for checkpoint routing. No experiment records are written."""
from pathlib import Path
import json

from action_build import REPO,ARMS
from action_parent import validate
from action_review import files,revision
from action_resume import make
from action_recheck import continue_review
from action_source import key,parse,device
from sprint_gate import decision
from five_banks import BANKS


def run():
    reference=json.loads((REPO/'official/opposedParent76.json').read_bytes())
    original=json.loads((REPO/'official/reachgrowplain72.json').read_bytes())
    selected=decision(REPO/'official')
    for j,tag in enumerate(ARMS):
        pin=Path('renew76'+tag+'v1')
        rev=revision(REPO,pin)
        header=dict(reference,code=rev,job='Renew'+tag.capitalize()+'S74U4000',
                    method=tag,ranking='1+p*(1-p)')
        validate(header)
        bad=dict(header,method=list(ARMS)[j-1])
        try:
            validate(bad)
        except AssertionError:
            pass
        else:
            raise AssertionError('wrong training parent')
        data,report=make(REPO,json.dumps(header).encode(),selected,rev)
        assert report['tag']==tag and report['age']==8
        assert data['action_signal.py']==(pin/'action_signal.py').read_bytes()
        nxt=continue_review(files(pin),'a'*40,header,original,report)
        assert ('renew80'+tag).encode() in nxt['more_transfer.py']
        for k in (72,76):
            for a in range(k+1,k+5):
                label=key(k,tag,a)
                assert parse(label)==(k,tag,a)
                assert [device(label,s) for s in BANKS]==[0,0,1,0,1]
    print('four synthetic resumptions, all evaluation routes, stale identities rejected')


if __name__=='__main__':
    run()
