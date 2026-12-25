"""Check the allocator against the exact source of the deployed price arm."""
import ast
import torch
from pathlib import Path
from renew_build import make
from renew_split import allocate,Plan
from shuffle_rollout import positive


def main():
    data,_=make(Path(__file__).resolve().parents[1],'price','price',20)
    f,=[x for x in ast.parse(data['renew_split.py']).body if isinstance(x,ast.FunctionDef) and x.name=='allocate']
    scope={'torch':torch,'Plan':Plan}
    exec(compile(ast.Module(body=[f],type_ignores=[]),'price_alloc','exec'),scope)
    a=torch.Generator().manual_seed(423)
    b=torch.Generator().manual_seed(423)
    cpu=torch.Generator().manual_seed(217)
    checks=0
    for k in range(128):
        age=torch.randint(0,350,(4096,),generator=cpu)
        age[:k]=0
        if k<4:
            age[k:]=8
        w=torch.where((torch.rand(4096,generator=cpu)<.4)&(age>0),.5,1.)
        task=torch.arange(len(age))%5
        for m in (0,1,7,19,20,21,80,4096):
            s=torch.zeros(4096,dtype=torch.double)
            idx=torch.where((age>=32)&(age<=128)&(w==1))[0][:m]
            s[idx]=torch.randint(1,6,(len(idx),),generator=cpu).double()
            p,c=allocate(task,age,w,s,a,20,restricted=True)
            q,c1=positive(p,c,s,age,w)
            r,c2=scope['allocate'](task,age,w,s,b,20,restricted=True)
            assert c1==c2 and torch.equal(a.get_state(),b.get_state())
            for x,y in zip(q,r,strict=True):
                assert torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y
            checks+=1
    print('SHUFFLE_PRICE_OK',checks)


if __name__=='__main__':
    main()
