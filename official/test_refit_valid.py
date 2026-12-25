import torch
from refit_valid import stats,vector,summarize,NOMINATIONS
from refit_fit import tensor_sha


def test():
    y=torch.tensor([[-2.,4.],[3.,1.],[4.,1.],[5.,1.],[7.,2.]],dtype=torch.double)
    w=torch.tensor([.25,1.,2.,.5,1.],dtype=torch.double)
    g=vector(y,w)
    assert g[0,0]==-.125 and g[2,0]==16.
    r=stats(g,g)
    assert r['ratios']==[1.,1.] and r['n']==5 and r['spread']==float(g[:,2].max()-g[:,2].min())
    assert stats(g[:0],g[:0])['n']==0
    assert stats(g[:1],g[:1])['ratios']==[None,1.]
    all_rows=torch.stack((g,g,g,g.flip(0)),dim=1)
    out=summarize([all_rows[:2],all_rows[2:]])
    assert out[NOMINATIONS[2]]['descending'][0]['observed']==g[2].tolist()
    assert tensor_sha(y,w)!=tensor_sha(w,y)
    assert tensor_sha(y,w)==tensor_sha(y.clone(),w.clone())
    print('Signed target, zero support, order, grouping and deterministic input receipts OK')


if __name__=='__main__':
    test()
