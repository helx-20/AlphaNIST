"""Rebuild the L2 sampling overlay over the sealed W113 0.4-noise source; do not launch any job."""
from hashlib import sha256
from pathlib import Path
import argparse

RISK='892f85b319d0e02f5b24e84b323f5da43a9123ca18567fdf0be1302635b88e49'
PIN='fd09c62ddffa8f22552bd46c7fd657cffcf0fed6775ecc939ae97b0f063076ad'
VERSIONS={"fnha":"45ab44d657b6c1e08acadc3789b25add8bbff9ac0c3d284c98fc6e30e81770f7","fnhb":"547e43b9a03264786cd420ca2fe7dd2391e6862cae484c978ff7082aa0a1aca8","fnhc":"4e04b1a98c6df1b98e0224d60cd5852627a33869cefb565a4f01224976b94b60","fcha":"23a2871ed05aaaceaa741092c6a22771339421c611c09ee372361cd165bed3b6","ffhb":"a85061a3ace8a89487a23768954d9732a5f46bfbe499e7075339510cc213526a"}


def digest(b):return sha256(b).hexdigest()


def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


def build(src,before,v,out):
    expected=VERSIONS[v]
    aux=v=='ffhb'
    risk=v in ('fcha','ffhb')
    seal=before/'version.sha'
    assert digest(seal.read_bytes())==PIN
    for line in seal.read_text().splitlines():
        h,f=line.split()
        assert '..' not in f and not f.startswith('/') and h==digest((before/f).read_bytes())
    files={p.name:p.read_text() for p in (before/'core').iterdir() if p.is_file()}
    def code(name):
        return (src/(name+'.py')).read_text().rstrip()+'\n'
    n=code('norm_draw')
    if v=='fnha':
        n=once(once(n,'INTERVAL=1','INTERVAL=5'),'PILOT=False','PILOT=True')
    if v=='fnhc':
        n=once(n,'INTERVAL=1','INTERVAL=20')
    if aux:
        n=once(n,'    w=drawer.weights.flatten().double()',
               '    assert drawer.denominator in (3840*32,n)\n    w=drawer.weights.flatten().double()*(n/drawer.denominator)')
    files['norm_draw.py']=n
    test=code('test_norm_draw')
    if not aux:test=test[:test.index('\ndef split_test():')]
    files['test_norm_draw.py']=test
    dr=files['risk_draw.py']
    files['risk_draw.py']=(dr[:dr.index('        s=self.st')]+'        from norm_draw import batches\n'
                           +'        yield from batches(self,num_mini_batches,num_epochs)\n\n'+dr[dr.index('    def finish_update'):])
    cov=files['risk_coverage.py']
    for a,b in [("'normalized_weight'","'cumulative_loss_weight'"),
                ("        select=torch","        paid=torch.zeros(n,device=draw.device,dtype=torch.double)\n        paid.scatter_add_(0,draw,normalized.double())\n        select=torch"),
                ('normalized[select]','paid[select]'),('(counts[:,0]==n).all()','((counts[:,0]>0)&(counts[:,0]<=n)).all()')]:
        cov=once(cov,a,b)
    files['risk_coverage.py']=cov
    files['search_trial.py']=once(files['search_trial.py'],'(8,12000)','(8,7000)')
    anc=once(files['clean_ancestor.py'],'fsta',v)
    if risk:
        anc=once(anc,"['CLEAN_SCORE_SHA']=='-'","['CLEAN_SCORE_SHA']=='"+RISK+"'")
        law=files['clean_law.py']
        replacement="\n    bad=full_catalog()\n    assert len(cells)==262144 and method() in ('base','rows')\n    return law(cells,risk,bad,'risk')\n\n\ndef start(target,trial):\n    from pool_runtime import BANK\n    from run_event import event\n    from target_training import fingerprint\n    proof=os.environ.get('CLEAN_SCORE_SHA','-')\n    src=Path(os.environ['CLEAN_SCORE'])\n    assert proof=='892f85b319d0e02f5b24e84b323f5da43a9123ca18567fdf0be1302635b88e49' and digest(src)==proof\n    doc=torch.load(src,map_location='cpu',weights_only=False)\n    assert doc['summary']['at']==128000\n    assert doc['summary']['current']=='ff85c1f28bf0540ecd2edd5e029c2a8c9386c1f1b2cddd96fdc08c326a7ccce9'\n    assert BANK=='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'\n    risk=doc['scores']\n    target.start_pool(risk,proof,0.,trial.name,None)\n    target.proposal.update(screen=CERT,variant='norm-risk',global_mass=.5)\n    d=target.draw\n    assert not (d.p[target.first.to(d.p.device).long()]==0).any()\n    event('CLEAN_TARGET',target.seed,method(),CERT,proof,fingerprint([d.p,d.q]))\n\n\ndef before_reset(target,name,model):\n    from target_training import fingerprint\n    from run_event import event\n    d=target.draw\n    assert d.total==d.tick==0 and not d.at and not d.order and len(d.tables)==1\n    assert model is None and torch.equal(d.tables[0],d.q)\n    assert torch.equal(ratio(d.p,d.q).float(),d.ratio)\n    assert int((d.p==0).sum())==int((d.q==0).sum())==0\n    assert not torch.equal(d.p,d.q) and (d.ratio>0).all()\n    assert (d.p<=d.q*2).all() and d.ratio.max()<=2.\n    assert (d.cdf.diff()>=0).all() and d.cdf[-1]==1\n    target.origin=name\n    event('CLEAN_TABLE',target.seed,fingerprint([d.p,d.q]),fingerprint([d.ratio]))\n\n\n"
        files['clean_law.py']=law[:law.index('def make(cells,risk):')]+'def make(cells,risk):'+replacement+law[law.index('def first_batch('):]
    files['clean_ancestor.py']=anc
    guard=once(files['commit_guard.py'],'ranks=2,stats=torch.stack(draws.ledger)','ranks=2,probe=draws.pilots,stats=torch.stack(draws.ledger)')
    if aux:
        files['segment_fork.py']=code('segment_fork')
        for a,b in [
            ('    unwrapped_act=alg.act','    from segment_fork import Fork\n    segment=Fork(target,cover,draws,raw)\n    unwrapped_act=alg.act'),
            ('    def tracked_act(obs):','    def tracked_act(obs):\n        if ticks%32==0:\n            segment.open(ticks,obs,last)'),
            ('            target.before(ticks,slots,lineage,w,cover.root,tree_age)',
             '            segment.check(ticks,actions,w,slots)\n            target.before(ticks,slots,lineage,w,cover.root,tree_age)'),
            ('target.slots.add(slots,cells%5,torch.ones_like(w),tree_age','target.slots.add(slots,cells%5,lineage,tree_age'),
            ('        last.masked_fill_(done,ticks)','        if not tail:\n            segment.close(ticks,done)\n        last.masked_fill_(done,ticks)'),
            ('        feedback.finish()','        feedback.finish()\n        segment.save(ticks)')]:
            guard=once(guard,a,b)
    files['commit_guard.py']=guard
    for name,body in files.items():
        if name.endswith('.py'):compile(body,name,'exec')
    manifest=''.join(digest(files[p].encode())+'  core/'+p+'\n' for p in sorted(files))
    assert digest(manifest.encode())==expected,(v,digest(manifest.encode()))
    if out is not None:
        out.mkdir(exist_ok=False)
        (out/'core').mkdir()
        for name,body in files.items():(out/'core'/name).write_text(body)
        (out/'version.sha').write_text(manifest)
    print(v,expected)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('v',choices=VERSIONS)
    parser.add_argument('--out',type=Path)
    build(Path(__file__).parent,**vars(parser.parse_args()))
