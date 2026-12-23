"""Reconstruct the original zero-entropy continuation with an isolated classifier update."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


BASE='a71cf15eda9ff70894bfcc7830d40245f0cc737e'
EXTRA=('refresh_hook.py','refresh_samples.py','refresh_fit.py')


def insert(text,after,addition):
    marker=after+'\n'
    if text.count(marker)!=1:
        raise ValueError('Non-unique insertion point '+after)
    return text.replace(marker,marker+addition+'\n')


def adapt(name,src):
    # Only the method arm in this isolated directory gains a new output name.
    if name=='search_trial.py':
        src=insert(src,"        family='Extend' if self.offset else 'Search'",
                   "        if self.offset and self.name=='mean': family='Refresh'")
    if name=='commit_guard.py':
        src=insert(src,'    splitter=None','''    from refresh_hook import Refresh
    assert diagnostics.trial.name=='mean' and getattr(reset_info,'recursive_split',False) and cover is not None
    refresh=Refresh(diagnostics.trial,target,reset_info.split_net,env.device,int(raw.cfg.seed))''')
        src=insert(src,'                        splitter.copy(p.src[p.owner],p.dst,obs)',
                   '                        refresh.copy(ticks,p.src[p.owner],p.dst)')
        src=insert(src,'                    if primary:\n                        print("SPLIT_TOTAL", ticks, sum(by_rank), by_rank, flush=True)',
                   '            if not tail:\n                refresh.observe(ticks,obs,raw.episode_length_buf,cover.root)')
        src=insert(src,'                failure=done & ~(success & ~fail)',
                   '                refresh.close(ticks,cover.roots[(ticks-1)%32],tree_age,slots,cells%5,lineage,done,failure,fail)')
        src=insert(src,'            draws.finish_update(ticks,multi,primary)',
                   '        refresh.update(ticks)')
        src=insert(src,'        tail = True','        refresh.finish()')
    ast.parse(src)
    return src


def files(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    keys=git('ls-tree','-r','--name-only',BASE+':official').decode().splitlines()
    paths=[k for k in keys if k.endswith('.py') or k=='scoreSweep53.json']
    assert all(len(Path(p).parts)==1 or Path(p).parts[0]=='five_terms' for p in paths)
    # Read all frozen sources in one git process.
    query=''.join(BASE+':official/'+p+'\n' for p in paths)
    data=subprocess.check_output(['git','-C',str(repo),'cat-file','--batch'],input=query.encode())
    offset=0
    out={}
    changed=[]
    for p in paths:
        end=data.index(b'\n',offset)
        _,kind,length=data[offset:end].split()
        assert kind==b'blob'
        content=data[end+1:end+1+int(length)]
        offset=end+2+int(length)
        if p in ('commit_guard.py','search_trial.py'):
            fresh=adapt(p,content.decode()).encode()
            assert fresh!=content
            changed.append(p)
            content=fresh
        out[p]=content
    assert sorted(changed)==['commit_guard.py','search_trial.py'] and offset==len(data)
    for p in EXTRA:
        assert p not in out
        out[p]=(repo/'official'/p).read_bytes()
        ast.parse(out[p])
    return out


def build(repo,dest,create):
    data=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for p,b in data.items():
            with (dest/p).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    sha={k:hashlib.sha256(b).hexdigest() for k,b in sorted(data.items())}
    return dict(base=BASE,sha=sha)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
