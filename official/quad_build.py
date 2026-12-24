"""Double the data for each PPO update on the open 72k restart. Two original risk collectors."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
import reach_build
from renew_build import CONTROL,RECEIPT,encode


def files(repo):
    folder=repo/'official'
    content=(folder/'reachgrowplain72.json').read_bytes()
    assert sha256(content).hexdigest()==RECEIPT
    data,source=reach_build.files(repo,content)
    original=dict(base=reach_build.BASE,source=source,anchors=RECEIPT,sha=reach_build.manifest(data))
    assert sha256(encode(original)).hexdigest()==CONTROL
    assert 'quad_watch.py' not in data
    data['quad_watch.py']=(folder/'quad_watch.py').read_bytes()

    def change(filename,*pairs):
        src=data[filename].decode()
        for a,b,*num in pairs:
            assert src.count(a)==(num[0] if num else 1),(filename,a,src.count(a))
            src=src.replace(a,b)
        ast.parse(src)
        data[filename]=src.encode()

    change('continuation.py',('dist.get_world_size() != 2','dist.get_world_size() != 4'),
           ('Expected two synchronized ranks','Expected four synchronized ranks'),
           ('checkpoints = [None, None]','checkpoints = [None] * 4'),
           ('checkpoints[0] != checkpoints[1]','any(item != str(path) for item in checkpoints)'))
    change('search_trial.py',("family='Extend' if self.offset else 'Search'","family='Quad'"),
           ('return self.first,self.first+1','return tuple(range(self.first,self.first+4))'),
           ('dist.get_world_size()==2','dist.get_world_size()==4'))
    change('pool_runtime.py',('trial.seeds.index(seed)]','trial.seeds.index(seed)%2]'),
           ('dist.get_world_size()==2','dist.get_world_size()==4'),
           ("self.bank['materials'][dist.get_rank()]","self.bank['materials'][dist.get_rank()%2]"),
           ("SEEDS[dist.get_rank()]","SEEDS[dist.get_rank()%2]"))
    change('flow_hook.py',('per two-worker run','from the first two of four workers'),
           ('dist.get_world_size()==2','dist.get_world_size()==4'),
           ('return self.index<len(self.cohorts)','return self.rank<2 and self.index<len(self.cohorts)'),
           ("""        payload=self.samples.collect(c)
        result=check_law(payload,c,self.draw.cells,self.draw)
        event('FLOW_PATHS',self.rank,tick,result['paths'],result['roots'],result['held'])
        files=samples(self.folder,tick)
        with files[self.rank].open('xb') as f:
            torch.save(dict(payload,rank=self.rank,network=self.state),f)
        del payload""","""        files=samples(self.folder,tick)
        assert len(files)==2
        if self.rank<2:
            payload=self.samples.collect(c)
            result=check_law(payload,c,self.draw.cells,self.draw)
            event('FLOW_PATHS',self.rank,tick,result['paths'],result['roots'],result['held'])
            with files[self.rank].open('xb') as f:
                torch.save(dict(payload,rank=self.rank,network=self.state),f)
            del payload"""))
    change('weighted_ppo.py',("group['lr']=alg.learning_rate","group['lr']=alg.learning_rate\n    return measured"),
           ('    calls=0','    calls=0\n    from quad_watch import audit_before,check,report\n    trace=[]'),
           ('            adapt(alg,kl,w)','            measured=adapt(alg,kl,w)\n            trace.append((measured,alg.learning_rate))'),
           ('        loss.backward()',"""        loss.backward()
        assert alg.gpu_world_size==4 and len(w)==32768
        if alg.pool_update==1:
            ref=audit_before(alg)"""),
           ('            alg.reduce_parameters()',"""            alg.reduce_parameters()
        if alg.pool_update==1:
            check(alg,ref,calls+1,False)"""),
           ('        alg.optimizer.step()',"""        if alg.pool_update==1:
            check(alg,ref,calls+1,True)
        alg.optimizer.step()"""),
           ('    alg.critic.update_normalization(obs)','    alg.critic.update_normalization(obs)\n    report(alg,trace)'))
    return data


def build(repo,dest,create):
    data=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(parent=RECEIPT,control=CONTROL,sha=reach_build.manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
