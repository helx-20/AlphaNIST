"""Shared slots, separate tables, competing failure causes and sign changes."""
import numpy as np

from replication_cells import table


def run():
    key=np.array([0,0,2,8192,8192,5])
    cell=np.array([0,0,5,0,0,34])
    flags=np.array([[0,1,1,0],[3,1,0,1],[2,0,3,0],[0,3,0,3],[0,2,0,0],[1,0,2,3]])
    times=np.array([[1,1,2,9],[375,5,8,1],[6,2,375,1],[1,375,1,375],[5,6,6,2],[5,1,375,375]])
    data=table(key,cell,flags,times)
    q=data['all']
    assert q['wins']==[2,2] and q['losses']==[3,2] and q['net']==[-1,0]
    assert q['net_by_cause']==[[-1,1,0,-1],[-1,1,0,0]]
    assert q['change_in_failures']==[[1,0,0,0],[1,-1,-1,1]]
    assert q['slots']==dict(observed=4,signs=[[1,1,0],[0,0,0],[0,1,1]],
                            max_deficit=[2,1],max_gain=[1,1])
    assert data['cells'][0]['slots']['observed']==2 and data['cells'][0]['trials']==4
    assert data['cells'][10]['slots']['observed']==0 and data['cells'][10]['net']==[0,0]
    assert data['tasks'][0]['net']==[-2,0] and data['tasks'][4]['net']==[1,0]
    reverse=[1,0,3,2]
    r=table(key,cell,flags[:,reverse],times[:,reverse])['all']
    assert r['net']==[1,0] and r['slots']['max_gain']==[2,1]
    args=[key,cell,flags,times]
    for i,j,v in [(0,2,0),(0,1,-1),(1,0,5),(1,0,35),(2,(0,0),4),
                  (3,(0,1),6),(3,(1,0),374),(3,(2,0),5),(3,(0,0),0)]:
        changed=[x.copy() for x in args]
        changed[i][j]=v
        try:
            table(*changed)
        except AssertionError:
            continue
        raise AssertionError((i,j,v))
    print('REPLICATION_CELLS_OK')


if __name__=='__main__':
    run()
