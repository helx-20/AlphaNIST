"""Both ranks must apply the declared schedule and share the adaptive learning rate."""
from five_banks import OFFICIAL
from global_audit import schedule
from pool_schedule import PARENT_LR


def case(n,boundary):
    lines=[f'POOL_PARENT {s} {OFFICIAL} 54000 1080020 8650883072 {PARENT_LR}' for s in (66,67)]
    rates=[PARENT_LR]+[1.e-5 if i%2 else 2.e-5 for i in range(n)]
    for i in range(1,n+1):
        lines.append(f'AUDIT {i*32} [0] lr {rates[i-1]}')
        for s in (66,67):
            lines.append(f'POOL_UPDATE {s} {i} {.006 if i<=boundary else 0.} {rates[i]}')
    info=schedule(lines,n)
    fresh=[s.replace('POOL_PARENT 66 ','POOL_PARENT 142 ').replace('POOL_PARENT 67 ','POOL_PARENT 143 ')
           .replace('POOL_UPDATE 66 ','POOL_UPDATE 142 ').replace('POOL_UPDATE 67 ','POOL_UPDATE 143 ')
           for s in lines]
    assert schedule(fresh,n,(142,143))==info
    for seeds in ((66,67),(144,145),(142,142),(142,144)):
        try:
            schedule(fresh,n,seeds)
        except AssertionError:
            continue
        raise AssertionError('accepted wrong training seeds')
    assert info['open']==boundary and info['closed']==n-boundary
    assert info['lr'][0]['floor']==min(n,1000)//2
    for j in [0,1,2,-1,-2,3*boundary+1]:
        changed=lines.copy()
        changed[j]=changed[j].replace('POOL_PARENT','MISSING').replace('[0] lr','[0] lr 0')
        if j==2:
            changed[j]=lines[j].split(' lr ')[0]+' lr 0.00001'
        if 'POOL_UPDATE ' in changed[j]:
            p=changed[j].split()
            p[3]='0.006' if float(p[3])==0 else '0.0'
            changed[j]=' '.join(p)
        try:
            schedule(changed,n)
        except AssertionError:
            continue
        raise AssertionError(j)


if __name__=='__main__':
    case(36,24)
    case(5000,4000)
    print('SCHEDULE_OK')
