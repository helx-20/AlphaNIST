from restart_noise_panel import *

def test():
    assert NAMES8==('s84plain84','x97nr88','x97ns84','w88backmild88','g78r3','x97cr88','x97cs84','u97backmild88')
    v=effects(np.array([1,4,8,14,8,3,7,1]))
    assert list(v.values())==[3,6,7,10,4.5,8.5,3,-5,-6,-1,-2,-5.5,-1.5,-1]
    rng=np.random.default_rng(8033)
    x=rng.integers(0,3,size=(5,5,48,8))
    ix=np.broadcast_to(np.arange(48)//2,x.shape[:-1]).copy()
    d=compare(x,ix,200)
    assert d['family']==14 and d['reps']==200 and d['critical']>0
    z=(x==0).sum((0,1,2))
    for j,q in enumerate(SCALES):
        i=4*j
        v=d['items']
        assert v[q+'_mean0']['net']==z[i+1]-z[i]
        assert v[q+'_mean']['net']+v[q+'_noise']['net']==z[i+3]-z[i]
    x[:]=1
    assert not any(compare(x,ix,100)['passes'].values())
    print('Both orders, paired totals and null outcomes passed')

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        torch.set_num_threads(2)
        p,old,f=models(Path(sys.argv[1]))
        assert set(p)==set(NAMES8)
        print(f,digest(f))
