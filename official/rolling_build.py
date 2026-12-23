"""Isolate the rolling classifier arm from both the frozen ranking and the entropy control."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


BASE='e55aa1e089997073b78469398f1b9cb130bbd3e6'
EXTRA=('rolling_hook.py','rolling_samples.py','rolling_fit.py','rolling_law.py')
PATCH=('commit_guard.py','online_starts.py','risk_bands.py','search_trial.py')


def insert(text,after,addition):
    marker=after+'\n'
    if text.count(marker)!=1:
        raise ValueError('Non-unique insertion point '+after)
    return text.replace(marker,marker+addition+'\n')


def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def adapt(name,src):
    if name=='search_trial.py':
        src=insert(src,"        assert self.name in METHODS",
                   """        if self.name=='rolling':
            assert not self.offset and self.first==66 and self.updates in (128,6000)
            return""")
        src=replace(src,"if self.name in ('reference','repeat') else 0.",
                    "if self.name in ('reference','repeat','rolling') else 0.")
        src=insert(src,'    def control(self):',
                   "        if self.name=='rolling' and self.updates==128:\n            raise ValueError('No paired control for this engineering check')")
    if name=='risk_bands.py':
        src=replace(src,"LONG_BANDS={'bandlong'", "LONG_BANDS={'rolling':(8,'any'),'bandlong'")
        src=replace(src,"'bandlong','bandvar',*LIMITS","'bandlong','bandvar','rolling',*LIMITS")
        src=replace(src,'bandlong=32,bandvar=32','bandlong=32,bandvar=32,rolling=8')
        src=replace(src,"    prob=info['probabilities'].numpy().astype(np.float64)",
                    """    if method=='rolling':
        from rolling_law import at_refresh
        info=at_refresh(info,refresh)
    prob=info['probabilities'].numpy().astype(np.float64)""")
    if name=='online_starts.py':
        src=replace(src,'        law=propose(self.cells,self.history,self.method,self.band_info,refresh=c+1)',
                    """        from rolling_law import at_refresh
        assert self.method=='rolling'
        current=at_refresh(self.band_info,c+1)
        law=propose(self.cells,self.history,self.method,current,refresh=c+1)""")
    if name=='commit_guard.py':
        src=insert(src,'    tail = False',"""    from rolling_hook import Rolling
    assert online is target.draw and splitter is None and cover is not None and not scored
    updater=Rolling(diagnostics.trial,target,env.device,int(raw.cfg.seed))
    act=alg.act
    def rolling_act(obs):
        if not tail:
            updater.observe(ticks,obs,raw.episode_length_buf,cover.root)
        return act(obs)
    alg.act=rolling_act""")
        src=insert(src,'                        online.observe(ticks,slots,tree_age,w,done,done & ~(success & ~fail),fail,receipts)',
                   """                        updater.close(ticks,cover.roots[(ticks-1)%32],tree_age,slots,cells%5,
                                      w,done,done & ~(success & ~fail),fail,receipts)""")
        src=insert(src,'            draws.finish_update(ticks,multi,primary)',
                   '        updater.update(ticks)')
        src=insert(src,'        tail = True','        updater.finish()')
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
        if p in PATCH:
            fresh=adapt(p,content.decode()).encode()
            assert fresh!=content
            changed.append(p)
            content=fresh
        out[p]=content
    assert tuple(sorted(changed))==PATCH and offset==len(data)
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
