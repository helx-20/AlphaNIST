"""Exercise both legs, including the 86k and 88k optimizer offsets, without simulation."""
from copy import deepcopy
import os,json,tempfile,subprocess,sys
from pathlib import Path
from pick_long_build import advance,original,HERE,ARMS,ENTRY,sha256,phase,write
from pick_bracket import checked,ordinary,evidence,compare


def bad(f,*args):
    try:
        f(*args)
    except (AssertionError,RuntimeError):
        return
    raise ValueError('fault accepted')


def bracket(first):
    doc=ordinary(HERE,first)
    assert evidence(doc,first,HERE)['changes'][0]['changed']==0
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
s,o=k-4,1000*(k-84)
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
    old=(HERE/'pickLong118mixed86.json').read_bytes()
    for s in (82,84):
        bracket(s)
    for tag in ARMS:
        upstream=original(tag)['reach.json']
        d=json.loads(old)
        d.update(code=ENTRY[tag],dataset=tag,job=f'{ARMS[tag]}GrowplainS80U2000')
        for k in (86,88):
            if k==88:
                a=phase(k)
                d.update(age=a['age'],count=a['count'],steps=a['steps'],seeds=[80+2,81+2],previous=d['actor'],
                         job=f'{ARMS[tag]}GrowplainS82U2000',code='d'*40,actor='e'*64,upstream=sha256(upstream).hexdigest())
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
                subprocess.run([sys.executable,'-c',RUN,tag,str(k)],env=env,cwd=tmp,check=True)
            upstream=entry
    print('2 arms x 2 phases, 60 malformed receipts, 264 RNG faults, 8,000 rollout numbers checked')


if __name__=='__main__':
    test()
