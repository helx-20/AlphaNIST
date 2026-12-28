"""Regression check against the two independent, already-archived selector and bag snapshots."""
import json
import sys
import types

from joint_build import ARMS,D_RECEIPT,SOURCE,BASE_PACKET,BASE_BAG,verify,existing,merge,proof
from dense_build import MAIN,AUDIT,original,edit,write,Path
from packet_build import derive

def rejected(f):
    try:
        f()
    except (AssertionError,RuntimeError):
        return
    raise AssertionError('missing rejection')


def read(name):
    return {str(f.relative_to(name)):f.read_bytes() for f in Path(name).rglob('*') if f.is_file() and '__pycache__' not in f.parts}


def test():
    existing('bag88deepbagv1',BASE_BAG)
    b=read('bag88deepbagv1')
    a=read('auditbag88deepbagv1r1')
    base=original(MAIN)
    t=[]
    for k,v in ARMS.items():
        existing('packet86'+v+'v1',BASE_PACKET[v])
        src=read('packet86'+v+'v1')
        assert src==derive(v)
        joint=merge(base,b,src,k)
        assert joint['weighted_ppo.py']==base['weighted_ppo.py']
        assert joint['packet_rollout.py']==src['packet_rollout.py']
        assert joint['grow_source.py']==b['grow_source.py']
        t.append(joint)
        rejected(lambda:merge(base,dict(b,weighted_ppo=b'x'),src,k))
        rejected(lambda:merge(base,{**b,'weighted_ppo.py':b'x'},src,k))
        rejected(lambda:merge(base,b,{**src,'weighted_ppo.py':b'x'},k))
        rejected(lambda:merge(base,{**b,'starts.json':b'x'},src,k))
    assert {k for k,v in t[0].items() if t[1].get(k)!=v}=={'search_trial.py','commit_guard.py'}
    q=proof(a,'0'*40)
    assert b"('dbalance','dshuffle')" in q['packet_review.py']
    for k,x in q.items():
        compile(x,k,'exec')
    guard=types.ModuleType('guard')
    exec(q['packet_begin.py'],vars(guard))
    orig=json.loads(verify(Path('DeepbagGrowplainS80U4000.json'),D_RECEIPT))
    def play(row,short,change=None):
        out=[]
        emit=guard.checked(lambda *v:out.append(v),orig['actions'],short)
        for i in range(32):
            before=row['before'][i] if change!=('before',i) else 'corrupt'
            after=row['after'][i] if change!=('after',i) else 'corrupt'
            action=row['actions'][i] if change!=('sample',i) else 'corrupt'
            emit('GROW_ACTION',row['seed'],i,before,after,action)
        emit('GROW_BEFORE_UPDATE',row['seed'],row['update'] if change!='update' else 'corrupt')
        assert out[-1]==('PACKET_STREAM_OK',row['seed'],32)
    for row in orig['actions']:
        for short in (True,False):
            play(row,short)
            play(row,short,('sample',1))
            rejected(lambda:play(row,short,('sample',0)))
            for i in range(32):
                for key in ('before','after'):
                    rejected(lambda:play(row,short,(key,i)))
        play(row,True,'update')
        rejected(lambda:play(row,False,'update'))
    print('two sealed parent combinations and pilot / full stream guard OK')


if __name__=='__main__':
    test()
