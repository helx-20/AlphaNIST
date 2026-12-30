"""Compare all 8,000 seeded shuffle orders and both schedule branches with the original code."""
from pathlib import Path
from hashlib import sha256
import json,os,tempfile,subprocess,sys
from pick_long_build import V1,W1,HERE,phase,files,build,advance,write
from pick_random_check import random_only


PROGRAM=r"""
import torch,numpy as np
import sys
from unittest.mock import patch
from packet_rollout import local,number,shuffle_order
from packet_replay import verify_step
from balance_pool import partitions


def reject(row,u,rank,n,pilot=False):
    try:
        verify_step(row,'shuffle',rank,u,n,pilot)
    except (AssertionError,TypeError):
        return
    raise AssertionError('bad evidence accepted')


offset=(int(sys.argv[1])-84)*1000
torch.set_num_threads(1)
n=4096
features=torch.arange(n*8,dtype=torch.float32).reshape(n*4,2)
base=torch.get_rng_state()
for rank in [0,1]:
    for u in range(1,2001):
        seed=local(u,rank)
        assert seed==10000000+100*(u+offset)+19*rank
        assert number(u)==np.random.default_rng([977512,u+offset]).integers(4)
        chosen=shuffle_order(seed,n)
        assert chosen.dtype==np.int64 and chosen.shape==(4,n)
        if u in [1,100,2000]:
            actual=partitions(features,1,seed+10)[0]['shuffle']
        else:
            # The comparison partition is unused and consumes its own local seed.
            with patch('balance_pool.allocate',lambda x,seed:np.arange(n*4).reshape(4,n)):
                actual=partitions(features,1,seed+10)[0]['shuffle']
        np.testing.assert_array_equal(chosen,actual)
        if u not in [1,2,36,37,99,100,101,1000,1999,2000]:
            continue
        r=dict(step=u,seed=seed,which=number(u),orders=torch.from_numpy(chosen),avg=0.,sd=1.,mass=1.,weight=1.,
               groups=torch.zeros((4,2,5),dtype=torch.long),error=None,scores=None,dim=None)
        r['groups'][:,0,0]=n*32
        with_data=dict(r,proof='d'*64,used='e'*64,error=[.0001]*4,dim=2,
                       scores=dict.fromkeys(['time','balance','shuffle'],[0.,0.]))
        complete=(u==1 or u%100==0)
        good,bad=(with_data,r) if complete else (r,with_data)
        verify_step(good,'shuffle',rank,u,n)
        reject(bad,u,rank,n)
        reject(dict(good,orders=good['orders'].flip(1)),u,rank,n)
        reject(dict(good,which=(number(u)+1)%4),u,rank,n)
        reject(dict(good,seed=seed+1),u,rank,n)
        reject(dict(good,error=[.001]*4),u,rank,n)
        if u<=36:
            verify_step(with_data,'shuffle',rank,u,n,True)
            reject(r,u,rank,n,True)
assert torch.equal(base,torch.get_rng_state())
print('matched',int(sys.argv[1]),4000,'full shuffle arrays and sampled diagnostics')
"""


def test():
    for tag,rev in [('wpick',W1),('mixed',V1)]:
        pin='pick88'+tag+'v1'
        assert build(tag,86,rev,False)==json.loads(Path(pin+'.json').read_bytes())
    start=(HERE/'pickLong118mixed86.json').read_bytes()
    for k in [86,88]:
        if k==86:
            pair=files('mixed',k,V1)
        else:
            d=json.loads(start)
            x=phase(k)
            d.update(age=x['age'],count=x['count'],steps=x['steps'],seeds=[82,83],previous=d['actor'],
                     job='MixedGrowplainS82U2000',code='f'*40,actor='e'*64,upstream=sha256(start).hexdigest())
            pair=advance('mixed',k,'d'*40,json.dumps(d).encode(),start)
        previous=pair[0]['packet_rollout.py']
        train,proof=random_only(*pair)
        assert previous!=train['packet_rollout.py']
        for key in [b'        order=orders[self.method]',b'        groups=counts']:
            assert previous.split(key)[1]==train['packet_rollout.py'].split(key)[1]
        with tempfile.TemporaryDirectory() as folder:
            tmp=Path(folder)
            write(tmp/'train',train,True)
            write(tmp/'proof',proof,True)
            path=os.pathsep.join(map(str,[tmp/'proof',tmp/'train',Path.cwd()/'auditreachgrowplain84v1r1']))
            env=dict(os.environ,PYTHONPATH=path,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
            subprocess.run([sys.executable,'-c',PROGRAM,str(k)],env=env,cwd=folder,check=True)
    print('prior sealed manifests and both candidate legs passed')


if __name__=='__main__':
    test()
