import torch
from pathlib import Path
from pick_repeat_scale import spec,ratio,native,label,endpoint,CELLS,SEEDS,CARDS,key,stamp,STD,validate,metadata
from pick_repeat_source import device,parse

def test():
    x={STD:torch.arange(2,10).float()*.01,'a':torch.randn(6)}
    for k,m in CELLS.items():
        assert k==key(m) and k=='yp'+m.lower() and stamp(k)['stage']==m
        assert endpoint(Path('rt'),k).parent.name==k and metadata(k).name=='pickRepeat118'+m+'.json'
        assert ratio(k)==(.6 if m[1]=='S' else 1.)
        assert native(m)[0]==label(m)
        assert parse(label(m))==(84,'wpick' if m[0]=='W' else 'mixed',int(m[-2:]))
        assert [device(label(m),s) for s in SEEDS]==CARDS
        z=spec(k,x,'A')
        for code in CELLS:
            s=spec(code,x,'A')
            assert torch.equal(s['actor_state_dict']['a'],x['a'])
            assert torch.equal(s['actor_state_dict'][STD],x[STD]*ratio(code))
            try:validate(z,s)
            except AssertionError:assert k!=code
            else:assert k==code
    for label0 in ('p88wpick85','p86mixed87','p86mixed84','p86plain86','p86wpick90','p86wpick85x'):
        try:parse(label0)
        except AssertionError:continue
        raise RuntimeError(label0)
    print('eight actor copies and 64 comparisons passed')

if __name__=='__main__':test()
