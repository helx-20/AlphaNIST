"""Joint slot/outcome evidence must recover both recorded marginal totals."""
from failure_parts import parts,cross,np
from failure_parts_note import assemble


def check():
    rng=np.random.default_rng(393)
    m,n=55,6
    g=rng.integers(0,n,m)
    u=rng.uniform(.5,2.,m)
    block=[]
    for j in range(8):
        code=rng.integers(0,3,220)
        slot=rng.integers(0,m,len(code))
        val=rng.normal(size=(len(slot),2))
        if j==1:code[code==2]=0
        v=parts(g,u,n,slot,code,val)
        brute=np.zeros_like(v)
        for s,c,x in zip(slot,code,val,strict=True):
            brute[g[s],c]+=x/u[s]
            brute[-1,c]+=x
        np.testing.assert_allclose(v,brute,atol=1.e-11)
        block.append(brute)
    a=np.stack(block)
    tab=np.zeros((8,n+1,8))
    tab[:,:,[4,5]]=a.sum(2)
    cnt=np.zeros((8,3,13))
    cnt[:,:,[11,12]]=a[:,-1]
    d=dict(grouped=dict(values=tab),rows=[dict(counts=x) for x in cnt])
    cross(a,d)
    for z in [a[:,:,::-1],a[::-1],a[:,::-1]]:
        try:cross(z,d)
        except AssertionError:pass
        else:raise AssertionError('swapped classes, batches or strata')
    ratios=np.vstack((np.ones(n),rng.uniform(.4,1.8,size=(2,n))))
    # Add positive control totals while retaining signed outcomes.
    raw=a+25.
    total=np.ones((len(raw),4,8))
    total[:,:,1]=rng.uniform(30.,90.,size=(len(raw),4))
    total[:,3,4:6]=raw[:,-1].sum(1)
    for m in range(3):
        total[:,m,4:6]=(raw[:,:-1].sum(2)/ratios[m,:,None]).sum(1)
    diff,only,time=assemble(raw,ratios,total)
    m=total[:,:,1].mean(0)
    ref=np.array([sum(raw[:,g].sum(0)/r for g,r in enumerate(row)) for row in ratios]+
                 [raw[:,-1].sum(0)])
    gain=ref*m[:,None,None]
    np.testing.assert_allclose(diff,(gain-gain[0])/gain[0].sum(0),atol=1.e-11)
    np.testing.assert_allclose(time,(m-m[0])[:,None]*ref.sum(1)/gain[0].sum(0))
    np.testing.assert_allclose(only,(ref-ref[0])/ref[0].sum(0),atol=1.e-11)
    total[1,2,4]+=1.
    try:assemble(raw,ratios,total)
    except AssertionError:pass
    else:raise AssertionError('different weight')
    print('Repeated slots, empty classes and both replay margins checked')


if __name__=='__main__':
    check()
