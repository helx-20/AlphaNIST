"""Cross entropy and reset law from one parent, keeping the restart and trainer fixed."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from cool_build import files as cooldown,BASE,manifest,replace

COOLED='0475ab1d1f2b497c651834cba7e0975808e42469f15056d8e8266bb42fae8a67'
KINDS={'matchclose':0.,'matchopen':.006}


def original(repo):
    d,z=cooldown(repo,'reclose')
    manifest0=dict(base=BASE,source=z,kind='reclose',sha=manifest(d))
    assert sha256((json.dumps(manifest0,indent=2)+'\n').encode()).hexdigest()==COOLED
    return d


def files(repo,name):
    entropy=KINDS[name]
    data=original(repo)
    def edit(k,src):
        ast.parse(src)
        data[k]=src.encode()
    # Distinct stems keep all generated startup tapes, logs, and checkpoints disjoint.
    for k,b in tuple(data.items()):
        if b'growplain' in b:
            assert k in {'commit_guard.py','five.py','search_trial.py','pool_runtime.py','flow_hook.py','grow_source.py'}
            edit(k,b.decode().replace('growplain',name))
    assert 'flat_source.py' not in data
    edit('flat_source.py',(repo/'official'/'flat_source.py').read_text())
    # Keep the second classifier and candidate table for origin checks. Only the actual sampling law changes.
    src=data['pool_draw.py'].decode()
    src=replace(src,'p,q=score_table(cells.cpu(),risk)',"""p,parent=score_table(cells.cpu(),risk)
        assert not torch.equal(parent,torch.full_like(p,1./len(p)))
        q=torch.full_like(p,1./len(p))
        from flat_source import law
        law(p,q,(p/q).float())""")
    edit('pool_draw.py',src)
    src=data['pool_runtime.py'].decode()
    edit('pool_runtime.py',replace(src,'self.proposal=dict(reference=stamp,global_mass=.5)',
                                    'self.proposal=dict(reference=stamp,global_mass=0.)'))
    src=data['grow_source.py'].decode()
    # Original entry hashes still identify the donor. Verify separately which table the first draw used.
    src=replace(src,'    check_law(name,d.p,d.q,d.ratio)',"""    from flat_source import TABLE,RATIO,law
    law(d.p,d.q,d.ratio)
    assert target.proposal['global_mass']==0.""")
    src=replace(src,"event('GROW_TABLE',target.seed,entry['risk'],entry['table'],entry['ratio'])",
                "event('GROW_TABLE',target.seed,entry['risk'],TABLE,RATIO)")
    src=replace(src,'    check_law(target.origin,d.p,d.q,d.ratio)',"""    from flat_source import law
    law(d.p,d.q,d.ratio)
    assert torch.equal(ids,(u*262144).long())""")
    edit('grow_source.py',src)
    if entropy:
        src=data['search_trial.py'].decode()
        edit('search_trial.py',replace(src,'def entropy(self):\n        return 0.',
                                          'def entropy(self):\n        return .006'))
        src=data['pool_schedule.py'].decode()
        src=replace(src,'OPEN={40:0,1000:0}','OPEN={40:40,1000:1000}')
        edit('pool_schedule.py',replace(src,'trial.entropy==0.','trial.entropy==.006'))
        src=data['flow_hook.py'].decode()
        edit('flow_hook.py',replace(src,'trial.entropy==0.','trial.entropy==.006'))
    assert all(b'growplain' not in b for b in data.values())
    return data


def build(repo,dest,name,create):
    data=files(repo,name)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,body in data.items():
            with (dest/k).open('xb') as handle:
                handle.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=COOLED,kind=name,entropy=KINDS[name],sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2],
                           sys.argv[3]=='create'),indent=2))
