"""Reject inconsistent counts even when the two ranks agree on total steps."""
from failure_report import accounting


def test():
    seeds=(66,67)
    config=['FIVE_FAILURE 0.04 -25.0 finite']*2+[
        f'FAILURE_INIT {s} 1.0 0.9 23 22 value_zero' for s in seeds]
    a=[131072,201,199,2,0,1,2,0]
    b=[131072,150,145,5,0,0,5,0]
    x=[4096*3200,40001,39400,400,201,2,601,0]
    y=[4096*3200,45000,44100,700,200,14,900,0]
    def log():
        return config+[f'FAILURE_COUNTS 32 {[a,b]}','AUDIT 32 [0, 351, 6, 345, 0] lr 0.1',
                       f'FAILURE_COUNTS 3200 {[x,y]}','AUDIT 3200 [0, 85001, 100, 83516, 0] lr 0.1']
    got=accounting(log(),3200,seeds)
    assert got['total']['negative']==1501 and got['total']['timeout']==401
    assert got['total']['simultaneous']==16 and got['total']['clean']==83500
    for i in range(8):
        x[i]+=1
        try:
            accounting(log(),3200,seeds)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'bad field {i} passed')
        finally:
            x[i]-=1


if __name__=='__main__':
    test()
    print('PASS')
