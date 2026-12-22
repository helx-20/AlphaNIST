"""Birth on a previously occupied lane, a nested split and an open root."""
import numpy as np
from copy_cells import partition
from score_report import segments


def test():
    cells=np.array([4,14],dtype=int)
    ends=np.array([[1,1,1,1,1,0,0],[2,0,0,2,1,0,0],
                   [6,0,0,4,1,1,1],[7,0,0,4,0,0,0]],dtype=np.int32)
    events=np.array([[1,0,0,0,2,2,2,1,1],[2,1,0,0,2,2,2,1,2]],dtype=np.int32)
    dropped=np.array([[3,1,0],[4,0,1]],dtype=np.int32)
    initial=np.arange(2,dtype=np.int32)
    times=segments(initial,initial,events,dropped,ends,2,4)
    counts=np.array([[7,1],[1,0]])
    mass=(times[1]-times[0])/times[-1]
    def apply(x):
        return partition(cells,ends,dropped,times,mass,x,initial,initial,2,4)
    s=apply(counts)
    assert s['steps'][4]==7 and s['copied_steps'][4]==5
    assert s['copies'][4]==2 and s['copies'][14]==0
    assert s['copy_failures'][4]==s['copy_safety'][4]==1
    assert s['new_starts'][4]==1 and s['closed_roots'][4]==0
    assert s['closed_roots'][14]==1 and s['steps'][14]==1
    assert s['loss_mass'][4]==3 and s['copy_loss_mass'][4]==1.5
    assert s['age_total'][4]==3 and s['before_32'][4]==2 and s['after_100'][4]==0
    try:
        apply(counts[::-1])
    except AssertionError:
        pass
    else:
        raise AssertionError('unchanged total but incorrect cell assignment accepted')
    print('COPY_CELLS_OK')


if __name__=='__main__':
    test()
