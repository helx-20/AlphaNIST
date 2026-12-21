"""A partial window cannot contribute invented task counts or a later branch."""
from training_budget import windows


def test():
    row=[[640,20,17,3,17]]*5
    first='FIVE_WINDOW 3200 '+str(row)
    audit='AUDIT 3200 [0, 100, 0, 85, 0] lr 0.0001'
    end='AUDIT 3232 [0, 102, 0, 86, 0] lr 0.0001'
    later='FIVE_WINDOW 6400 '+str(row)
    lines=[first,audit,end,later]
    steps,left=windows(lines,3232,1)
    assert steps.tolist()==[640]*5 and left==32
    steps,left=windows(lines,3200,1)
    assert steps.sum()==3200 and left==0
    for bad in [lines[1:],[first]+lines,[first,audit.replace('100','88'),end],
                [first.replace('640','641'),audit,end],[first,audit,end.replace('[0','[1')]]:
        try:
            windows(bad,3232,1)
        except (AssertionError,KeyError):
            continue
        raise AssertionError('accepted a malformed task report')


if __name__=='__main__':
    test()
    print('PASS')
