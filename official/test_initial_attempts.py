"""Only a clean, logged first-draw mismatch may count as a discarded start."""
from initial_attempts import first,reject
s=82
tag='StaybackGrowplainS82U4000'
def trace():
    rows=['AUDIT 32 [0, 4000]']
    for seed in [82,83]:
        for name in ['GROW_FIRST','GROW_TABLE','GROW_ACTION']:
            header=f'{name} {seed}'+(' 0' if name=='GROW_ACTION' else '')
            rows.append(header+(' '+'a'*64)*3)
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    ok=trace()
    ref=first(ok.encode(),s)
    bad=ok.replace('GROW_ACTION 82 0 '+('a'*64+' ')*2,'GROW_ACTION 82 0 '+('b'*64+' ')*2)
    msg='RESTART_INITIAL_MISMATCH 82 0 0 1\n'
    stop=f'STOP {tag} 78 1\n'.encode()
    record=reject((bad+msg).encode(),stop,tag,s,ref)
    assert record['mismatch']==[82]
    assert record['observed']==[82]
    both=bad.replace('GROW_ACTION 83 0 '+('a'*64+' ')*2,'GROW_ACTION 83 0 '+('c'*64+' ')*2)
    hidden=reject((both+msg).encode(),stop,tag,s,ref)
    assert hidden['mismatch']==[82] and hidden['observed']==[82,83]
    shown=reject((both+msg+msg.replace('82','83')).encode(),stop,tag,s,ref)
    assert shown['mismatch']==shown['observed']==[82,83]
    tests=[bad.replace('GROW_ACTION 83 0 a','GROW_ACTION 83 0 d')+msg,
           both.replace('GROW_ACTION 83 0 '+('c'*64),'GROW_ACTION 83 0 '+('a'*64))+msg,
           bad,ok+msg,bad+msg+msg,bad+msg.replace('82','83'),bad+msg.replace('0 0','1 0'),
           bad.replace('GROW_FIRST 82 a','GROW_FIRST 82 d')+msg,bad.replace('GROW_TABLE 83 a','GROW_TABLE 83 c')+msg,
           bad+msg+'AUDIT 64 [0]\n',bad.replace('GROW_ACTION 83 0','GROW_ACTION 83 3')+msg]
    for signal in ['POOL_UPDATE','SOLVER_FAULT','STAGED','VERIFIED','TRAIN_END']:
        tests.append(bad+msg+signal+' 82 1\n')
    cases=[(t.encode(),stop) for t in tests]+[((bad+msg).encode(),b'DONE\n')]
    for value,out in cases:
        try:
            reject(value,out,tag,s,ref)
        except AssertionError:
            continue
        raise AssertionError('Unexpected admission')
    print(len(cases),'startup corruptions rejected')
