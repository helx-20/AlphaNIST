import torch
from sensitivity_sample import pack,MAX


def run():
    d=torch.tensor([8,1,63,64,350,2])
    n=len(d)
    t,j=torch.where(torch.arange(MAX)[:,None]<d)
    matrix=torch.zeros(len(j),169)
    matrix[:,0]=j
    matrix[:,1]=t
    args=(torch.arange(n),torch.arange(n)%5,torch.ones(n),torch.ones(8),d,torch.arange(n)%3)
    v=pack(matrix.split(17),*args)
    for lane,group in enumerate(v['data'].split(d.tolist())):
        assert (group[:,0]==lane).all() and torch.equal(group[:,1],torch.arange(d[lane]))
    for bad in [matrix[1:],matrix[:-1],matrix*float('nan')]:
        try:
            pack([bad],*args)
        except AssertionError:
            pass
        else:
            raise ValueError('bad sample passed')
    print('first episode, reset and terminal inclusion checks OK')


if __name__=='__main__':
    run()
