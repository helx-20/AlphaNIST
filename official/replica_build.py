"""Rebuild each screening runtime before changing the training seed, never the physical bank."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import catalog_build
import flow_build
import pool_build
from rolling_build import BASE, replace

FAMILIES={
    'fixed': ('poolplain','pooltree'),
    'refresh': ('flowplain','flowtree'),
    'history': ('histplain','histtree','histlight','flatplain'),
}
# Exact hashes of the training manifests originally installed on the eight-card host.
PINS={
    'fixed': '959720642b6182b7e1bfb86ac17650e06c8202aafc6d26176071b30114d65df4',
    'refresh': '3caaaa93d25626aeee2dd395ad39c6de9b02704196dad0b0525433cb6f0d9cf3',
    'history': '5a2ea9f62b3c98e4ed64bcd9b46cd48cf2a4d6cd5866fd7e8265f0c8385d204d',
}
SEED_PAIRS=((142,144),(146,148))
SMOKE=180


def manifest(data):
    return {k:sha256(b).hexdigest() for k,b in sorted(data.items())}


def screening(repo,family):
    data={'fixed':pool_build,'refresh':flow_build,'history':catalog_build}[family].files(repo)
    if family=='fixed':
        # The later split routine accepts two additional quotas. Restore the exact earlier assertion.
        data['pool_split.py']=subprocess.check_output(
            ['git','-C',str(repo),'show','fd157da72c10d49cfb76351f2ff21223436637c6:official/pool_split.py'])
    stored=json.dumps(dict(base=BASE,sha=manifest(data)),indent=2)+'\n'
    assert sha256(stored.encode()).hexdigest()==PINS[family]
    return data


def adapt(name,src):
    if name=='search_trial.py':
        src=replace(src,'assert not self.offset and self.first==66 and self.updates in (36,5000)',
                    f"""assert not self.offset
            assert (self.first,self.updates)==({SMOKE},36) or (
                self.first in {sum(SEED_PAIRS,())} and self.updates==5000)""")
    elif name=='pool_runtime.py':
        if "    if stamp=='create':" in src:
            a=src.index("    if stamp=='create':")
            b=src.index('    assert digest(path)==stamp',a)
            src=src[:a]+src[b:]
        src=replace(src,"data['predictions'][SEEDS.index(seed)]",
                    "data['predictions'][trial.seeds.index(seed)]")
        src=replace(src,'assert self.seed==SEEDS[dist.get_rank()]',
                    'assert self.seed==trial.seeds[dist.get_rank()]')
        src=replace(src,"assert material['seed']==self.seed",
                    "assert material['seed']==SEEDS[dist.get_rank()]")
    else:
        assert name=='flow_hook.py'
        src=replace(src,'seed==SEEDS[self.rank]','seed==trial.seeds[self.rank]')
    ast.parse(src)
    return src


def files(repo,family):
    items=screening(repo,family)
    changed=['search_trial.py','pool_runtime.py']
    if family=='refresh':
        changed.append('flow_hook.py')
    for name in changed:
        items[name]=adapt(name,items[name].decode()).encode()
    return items


def build(repo,dest,family,create):
    data=files(repo,family)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for p,b in data.items():
            with (dest/p).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,screening=PINS[family],family=family,sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2],sys.argv[3]=='create'),indent=2))
