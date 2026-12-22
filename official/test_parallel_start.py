"""Running controls need no terminal ledger for staging. Never stand in for a final pair."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from parallel_start import stage,records
from search_trial import Trial
from state_risk import digest
from target_training import fingerprint


def reject(fn):
    try:
        fn()
    except (AssertionError,FileExistsError,ValueError):
        return
    raise AssertionError('invalid record accepted')


def exercise(folder,t):
    root=folder/'target20'
    c=t.control
    f=c.folder(root)
    f.mkdir(parents=True,exist_ok=False)
    log=folder/(c.stem+'.log')
    lines=[]
    mu=torch.ones(4096,13)
    friction=torch.ones(4096,14,3)
    for k in c.seeds:
        p=f/f'catalog-{k}.pt'
        state=torch.arange(8192*72).view(8192,72).float()
        state[:,0]=k
        item=dict(seed=k,state=state,cells=torch.arange(8192)%35,info={'five':True},
                  mu=mu,friction=friction,material=fingerprint([mu,friction]),
                  scores=torch.zeros(8192),high=torch.ones(8192))
        torch.save(item,p)
        lines.append(f'TARGET_START control {k} {digest(p)} {"e"*64} 0.0 0 age_zero')
        lines.append(f'SEARCH_START {c.stem} {k} 0.0 {t.updates}')
    clean='\n'.join(lines)+'\n'
    for bad in (lines[0]+'\n',clean+lines[0],clean.replace('age_zero','bad'),
                clean.replace(lines[0].split()[3],'0'*64),clean+'Traceback'):
        log.write_text(bad)
        reject(lambda:stage(root,t,folder))
        assert not t.folder(root).exists()
    log.write_text(clean)
    data=stage(root,t,folder)
    assert data['final_audit_required']
    assert not list(f.glob('control-*'))
    t.check(root)
    reject(lambda:stage(root,t,folder))
    for seed,r in zip(t.seeds,data['ranks'],strict=True):
        assert seed==r['seed'] and r['initial']=='e'*64
        assert digest(t.folder(root)/f'catalog-{seed}.pt')==r['bank']


if __name__=='__main__':
    torch.set_num_threads(2)
    with TemporaryDirectory() as folder:
        root=Path(folder)
        for name,n in [('ordinary',78),('score',66),('history',66)]:
            reject(lambda:stage(root,Trial(name,n,1000)))
        for name,n in [('history',74),('score',80),('mean',970)]:
            exercise(root/str(n),Trial(name,n,36 if n==970 else 1000))
    print('PARALLEL_START_OK')
