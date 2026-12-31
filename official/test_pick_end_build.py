"""Exercise 2,000 new selector offsets per arm and all pre-update RNG checks."""
from copy import deepcopy
import os,json,tempfile,subprocess,sys
from pathlib import Path
from pick_end_build import advance,HERE,ARMS,PARENTS,sha256,schedule,write,CONTROL,names
from pick_bracket import checked,compare


def bad(f,*args):
    try:
        f(*args)
    except (AssertionError,RuntimeError):
        return
    raise ValueError('fault accepted')


def bracket(first):
    doc=json.loads((HERE/'SearchGrowplainS86U4000.json').read_bytes())
    rows=doc['actions']
    pilot=deepcopy(rows)
    for r in pilot:
        r['actions'][0]='a'
        r['update']='b'
    compare(rows,pilot,first,False)
    bad(compare,rows,pilot,first,True)
    bad(compare,rows,pilot,first,False,True)
    for j,x in enumerate(pilot):
        for fault in range(67):
            output=[]
            f=checked(lambda *a:output.append(a),first,rows,pilot)
            for i in range(32):
                f('GROW_ACTION',first+j,i,'_' if fault==i else x['before'][i],
                  '_' if fault==32+i else x['after'][i],'_' if fault==64 else x['actions'][i])
            if fault==66:
                f('GROW_BEFORE_UPDATE',first+j,x['update'])
                assert output[-1][0]=='PACKET_STREAM_OK'
            else:
                bad(f,'GROW_BEFORE_UPDATE',first+j,'_' if fault==65 else x['update'])
                assert output[-1][0]=='PACKET_STREAM_MISMATCH'


RUN="""
import sys,torch,numpy as np
from importlib import import_module
from search_trial import Trial
import more_plan as p
import packet_rollout as base
tag=sys.argv[1]
k=int(sys.argv[2])
s,o=k-4,8000
from pick_bracket import ordinary,evidence
from pathlib import Path
assert k==90 and s==86
folder=Path(sys.argv[3])
assert evidence(ordinary(folder,s),s,folder)['changes'][0]['changed']==0
name='packet' if tag=='mixed' else 'wpick'
state=import_module(name+'_state')
assert state.SEEDS==p.SEEDS==(s,s+1)
assert state.AGES==p.AGES==((k+1)*1000,(k+2)*1000)
for suffix in ('_review','_replay','_transfer'):
    import_module(name+suffix)
assert p.RECEIPT['dataset']==tag and state.PARENTS[tag]==p.RECEIPT
for n in (36,1000,2000):
    age=k*1000+n
    u=36 if n==36 else 2000
    t=Trial('growplain',s,u)
    assert state.ident(tag,age)==(t.stem,u,'control')==(f'{tag.capitalize()}GrowplainS{s}U{u}',u,'control')
    line=f'VERIFIED /dir/model_{age}.pt {128*n} {128*n+15}\\n'.encode()
    assert state.cut(line+b'trail',age)==line
for step in range(1,2001):
    assert base.number(step)==np.random.default_rng([977512,step+o]).integers(4)
    for j in (0,1):
        assert base.local(step,j)==10000000+100*(step+o)+19*j
        if tag=='wpick':
            from wpick_rollout import selector
            P,v=selector(step,j,16)
            r=np.random.default_rng([118840,step+o,j])
            assert np.array_equal(P,r.permutation(64)) and v==r.random()
assert int(base.indices(np.arange(4096),1).min())==0
print('OK',tag,k,flush=True)
"""


def test():
    k=90
    bracket(86)
    for bad_k in (84,86,88,90.,92):
        bad(schedule,bad_k)
    for tag in ARMS:
        assert names(tag,k)[1]=='pick92'+tag+('v2' if tag=='mixed' else 'v1')
        upstream=(HERE/f'pickLong118{tag}88.json').read_bytes()
        d=json.loads(upstream)
        a=schedule(k)
        d.update(age=a['age'],count=a['count'],steps=a['steps'],seeds=[84,85],previous=d['actor'],
                 job=f'{ARMS[tag]}GrowplainS84U2000',code=PARENTS[tag],actor='e'*64,upstream=sha256(upstream).hexdigest())
        assert a['offset']==8000
        bad(advance,tag,k,'d'*40,json.dumps(dict(d,code=PARENTS['mixed' if tag=='wpick' else 'wpick'])).encode(),upstream)
        entry=json.dumps(d).encode()
        for key in ('code','dataset','job','age','steps','count','seeds','entropy_on','at','bank','selected',
                    'previous','upstream','records','physical'):
            bad(advance,tag,k,'d'*40,json.dumps(dict(d,**{key:'' if key!='records' else []})).encode(),upstream)
        src,proof=advance(tag,k,'d'*40,entry,upstream)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/'train',src,True)
            write(folder/'proof',proof,True)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(folder/'proof',folder/'train',
                     Path.cwd()/'auditreachgrowplain84v1r1'))),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
            subprocess.run([sys.executable,'-c',RUN,tag,str(k),str(HERE)],env=env,cwd=tmp,check=True)
    print('2 arms, 32 malformed receipts, 132 RNG faults, 4,000 offsets checked')


if __name__=='__main__':
    test()
