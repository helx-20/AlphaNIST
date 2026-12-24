"""Assert that exploratory selection cannot unlock another formal seed or change first-round scoring."""
from copy import deepcopy
from pathlib import Path
from explore_condition import CANDIDATE,CHOICE,CONTROL,FIRST,SELECTED,check_result,rationale,scope
from replica_choice import authorize

def reject(call,*args):
    try:
        call(*args)
    except AssertionError:
        return
    raise AssertionError('invalid scope or result accepted')


def test():
    root=Path(__file__).resolve().parent
    assert sum(rationale(root))==361
    for s in FIRST:
        scope(CANDIDATE,s,5000)
        reject(authorize,root/'replicaChoice63.json',CHOICE,CANDIDATE,s,5000)
    scope(CANDIDATE,180,36)
    for s,n in [(180,5000),(142,36),(146,5000),(148,5000),(66,5000)]:
        reject(scope,CANDIDATE,s,n)
    for m in (CONTROL,SELECTED,'histtree','histlight'):
        reject(scope,m,142,5000)
    result=dict(pairs=[dict(net=55),dict(net=20)],ci=dict(macro=dict(interval=[-.05,.11])),passed=False)
    base=dict(choice=CHOICE,round=1,seeds=list(FIRST),selected=SELECTED,control=CONTROL,passed=False,effect=result)
    check_result(base,result)
    changed=deepcopy(result)
    changed['pairs'][0]['net']=7
    reject(check_result,base,changed)
    for field,value in (('passed',True),('round',2),('selected',CANDIDATE),('seeds',[146,148])):
        reject(check_result,{**base,field:value},result)
    result['ci']['macro']['interval'][0]=.005
    reject(check_result,base,result)
    result['pairs'][1]['net']=0
    check_result(base,result)


if __name__=='__main__':
    test()
    print('Exploration condition, locked formal choice and seed boundaries passed')
