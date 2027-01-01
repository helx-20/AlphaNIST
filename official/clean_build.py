"""Build a private overlay only over the verified 84k growplain source bundle."""
from pathlib import Path
from hashlib import sha256
import sys

SHA='87eaf0c4a1e7b9b2eec6ddf1ce3c0750c2cf71548b52ed1b2ed2542e90236b46'
BASE='reachgrowplain84v1'
SCREEN={'initial_mask.py':'46ac99c5691dd56406ab1b883c56f6505f43155adf4a0f82551734b100c9198c',
        'initial_screen.py':'0c5bd5e1491cfb366d796c3eb15b173b960d7b7071daf2fe51d0ff1ad57bc351',
        'stable_engine.py':'fe3cb92fe6da8be30d7964c18024ea75c9556eb6049991be982291028d62953c'}
FILES=('clean_four.py','clean_law.py','clean_engine.py')


def digest(x):
    return sha256(x).hexdigest()


def build(root,out):
    src=Path(__file__).parent
    manifest=(root/(BASE+'.sha')).read_bytes()
    assert digest(manifest)==SHA
    table={k:h for h,k in [line.split() for line in manifest.decode().splitlines()]}
    def base(f):
        k=BASE+'/'+f
        content=(root/k).read_bytes()
        assert digest(content)==table[k]
        return content.decode()
    edits={}
    def sub(f,old,new):
        v=edits.setdefault(f,base(f))
        assert v.count(old)==1,(f,old,v.count(old))
        edits[f]=v.replace(old,new)

    sub('train.py',"        params = kwargs['cfg'].events", "        from clean_engine import setup\n        setup(kwargs['cfg'])\n        params = kwargs['cfg'].events")
    sub('train.py',"    finish = install(self, factor)", "    from clean_engine import valid\n    valid(self.env.unwrapped,True)\n    finish = install(self, factor)")
    sub('search_trial.py','self.updates in (36,4000)','self.updates in (8,36,200,500,1000,2000,4000)')
    sub('search_trial.py',"        family='Extend' if self.offset else 'Search'",
        "        from clean_law import method\n        family='Clean'+method().capitalize()+os.environ['CLEAN_VERSION']")
    sub('pool_schedule.py','OPEN={36:36,4000:4000}','OPEN={v:v for v in (8,36,200,500,1000,2000,4000)}')
    v=base('pool_runtime.py')
    v=v[:v.index('    rng=sampler._rng.numpy().copy()')]+'    from clean_law import start\n    assert mode=="control"\n    start(target,trial)\n'
    edits['pool_runtime.py']=v
    sub('pool_runtime.py','from grow_source import PARENTS,parent_risk,before_reset,first_batch',
        'from grow_source import PARENTS\nfrom clean_law import before_reset,first_batch')
    v=base('pool_draw.py')
    sub('pool_draw.py',v[v.index('        p,q=score_table'):v.index('        self.p,self.q,self.cdf=')],
        '        from clean_law import make,ratio\n        p,q,cdf=make(cells.cpu(),risk)\n')
    sub('pool_draw.py','(self.p/self.q).float()', 'ratio(self.p,self.q).float()')
    sub('target_reset.py','        w=self.p/self.q','        from clean_law import ratio\n        w=ratio(self.p,self.q)')
    sub('target_reset.py','slots=by_task(torch.ones_like(hits))','slots=by_task((self.p>0).long())')
    sub('target_reset.py','min_w=float(w.min())','min_w=float(w[self.p>0].min())')
    sub('flow_draw.py','        mass=(n*(p/q)).sum(0)','        from clean_law import ratio\n        w=ratio(p,q)\n        assert len(q)==1 and not (n[:,p==0]).any()\n        mass=(n*w).sum(0)')
    sub('flow_draw.py','float((p/q).min())','float(w[:,p>0].min())')
    sub('flow_draw.py','float((p/q).max())','float(w.max())')
    sub('flow_draw.py','(n*(p/q).square()).sum()','(n*w.square()).sum()')
    sub('flow_draw.py','(p*p/q).sum(1)','(p*w).sum(1)')
    sub('commit_guard.py','from flow_hook import Feedback','from clean_law import Frozen as Feedback')
    sub('commit_guard.py','    def check():','    def check():\n        from clean_engine import valid\n        valid(raw)')
    sub('commit_guard.py','            alg.storage.mini_batch_generator = draws.batches','            draws.alg=alg\n            alg.storage.mini_batch_generator = draws.batches')
    sub('commit_guard.py','        feedback.finish()',"""        feedback.finish()
        with (target.folder/f'four-{int(raw.cfg.seed)}.pt').open('xb') as f:
            torch.save(dict(tick=ticks,summary={i+1:x.cpu() for i,x in enumerate(draws.ledger) if x is not None}),f)
        assert len(draws.ledger)*32==ticks""")
    sub('risk_draw.py','        self.coverage=coverage','        self.seed=seed\n        self.coverage=coverage')
    sub('risk_draw.py','        normalized=w.flatten()*(n/w.sum())',
        """        from clean_four import resample
        assert self.loss and num_mini_batches==4 and num_epochs==5
        idx,normalized=resample(self,order,w.flatten())
        drawn=idx""")
    sub('risk_draw.py','expected=self.failed.sum().double() if self.loss else n*(w*self.failed).sum()/w.sum()',
        'expected=(4*w.flatten()[self.failed.flatten()]/normalized[self.failed.flatten()]).sum()/4')
    for f in FILES:
        edits[f]=(src/f).read_text()
    for f,h in SCREEN.items():
        # The first immutable pre-policy screen was sealed from LF-terminated files.
        b=(src/f).read_bytes().rstrip()
        edits[f]=next(s.decode() for s in (b+b'\n'*i for i in range(1,9)) if digest(s)==h)
    edits['reach.json']=base('reach.json')
    for f,body in edits.items():
        if f.endswith('.py'):compile(body,f,'exec')
    out.mkdir(exist_ok=False)
    for f,body in edits.items():(out/f).write_text(body)
    print('CLEAN_BUILD',BASE,SHA,len(edits))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
