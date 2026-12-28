from pathlib import Path
import sys
import torch
import advance_panel as mod


def test():
    for a in range(89,93):
        group,names,rules,old=mod.resolve(a)
        assert group==('plain',) and len(names)==2+(a>89)
        first=mod.policy.key(88,'plain',a)
        assert first==names[0]
        assert rules['plain_start']=={first:1,'w88plain88':-1}
        assert old['w88plain88']=='densePoint88.json'
        if a>89:
            last=mod.policy.key(88,'plain',a-1)
            assert rules['plain_adjacent']=={first:1,last:-1} and old[last]==f'steady92plain{a-1}.json'
    for a in (88,93,89.0):
        try:
            mod.resolve(a)
        except AssertionError:
            pass
        else:
            raise AssertionError(a)
    print('four ages, start and adjacent comparisons verified')


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    if len(sys.argv)==3:
        root=Path(sys.argv[1])
        for age in [int(sys.argv[2])]:
            assert 85<=age<=88
            key=mod.start.key(84,'plain',age)
            model,out=mod.start.source(root,key)
            aux=mod.policy.key(84,'plain',age)
            mod.verify_start(root,model,out,aux)
            for field in ('sha','parent','lr','log','copies','dataset'):
                try:
                    mod.verify_start(root,model,{**out,field:'other'},aux)
                except AssertionError:
                    pass
                else:
                    raise AssertionError(field)
        print('same raw training release for both labels at',age)
