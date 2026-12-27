"""Verify the ranking, action stream, advice accounting and build against the frozen experiment."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from aim_build import REPO,seal,PLAN,LIVE,EXTRA
from aim_live import ranking,BUNDLE
from sprint_gate import decision
from opposed_review import base,overlay
from sprint_build import edit


def revision(repo,pin):
    rev=pin.with_suffix('.commit').read_text().strip()
    assert len(rev)==40 and all(c in 'abcdef0123456789' for c in rev)
    for k in ['aim_build.py','focus_build.py','FOCUS_TRAIN_CN.md','action_build.py','action_signal.py','action_couple.py','AIM_TRAIN_CN.md',*EXTRA]:
        data=subprocess.check_output(['git','-C',str(repo),'show',rev+':official/'+k])
        assert data==(repo/'official'/k).read_bytes(),k
    assert json.loads(pin.with_suffix('.json').read_bytes())==seal(repo,pin,False)
    return rev


def files(pin):
    rev=revision(REPO,pin)
    r=json.loads(pin.with_suffix('.json').read_bytes())
    assert (r['plan'],r['live'],r['bundle'])==(PLAN,LIVE,BUNDLE)
    tag=r['tag']
    law=ranking(tag)
    assert r['ranking']==law
    cfg=decision(REPO/'official')
    data=overlay(base(REPO),cfg,rev)
    edit(data,'more_state.py',("TAG=='opposed'",f"TAG=='{tag}'"))
    edit(data,'more_transfer.py',("'renew76opposed'",f"'renew76{tag}'"))
    edit(data,'more_audit.py',('from opposed_check import verify','from aim_check import verify'),
         ("data['pairing']=pairing",f"data['pairing']=pairing\n    data['ranking']='{law}'"))
    del data['opposed_check.py']
    data['aim_check.py']=(REPO/'official'/'aim_check.py').read_bytes()
    raw=False
    edit(data,'renew_check.py',
         ("merit(v['pred'].numpy(),v['weight'].numpy())","1.+p.double()*(1.-p.double())" if raw else "v['pred'][:,0]"),
         ('exp=merit(self.choices[:,1:3],self.weight).numpy()',
          'p=self.choices[:,0].astype(np.float64)\n        exp=1.+p*(1.-p)' if raw else 'exp=self.choices[:,1]'),
         ("        p=v['p']","""        p=v['p']
        assert v['task'].shape==(4096,) and v['mu'].shape==(4096,8)
        assert torch.isfinite(v['mu']).all() and ((v['task']>=0)&(v['task']<5)).all()
        assert (v['pred'][:,0]>=1.).all()"""),
         ("basis='recorded_probability_and_prediction'","basis='recorded_probability_and_sensitivity'"))
    for k,x in data.items():
        ast.parse(x,filename=k)
    return data


def build(dest,pin,create):
    body=files(pin)
    if create:
        dest.mkdir()
        for name,b in body.items():
            with (dest/name).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[-1] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))
