"""Check the new reward contribution independently of official additive penalties."""
import math
import torch
from shaped import s1


def test_s1():
    x = torch.tensor([0.,.1,.4,10.,float('nan'),float('nan')])
    y = torch.tensor([0.,.02,.05,10.,.15,.15])
    ok = torch.tensor([0,0,0,0,0,1],dtype=torch.bool)
    v = .04*s1(x,y,ok)
    ref = []
    for a,b in zip(x[:4],y[:4]):
        hand = sum(1-math.tanh(a/z) for z in (.25,.06,.015))/3
        hole = sum(1-math.tanh(b/z) for z in (.6,.15,.04,.01))/4
        ref.append(.0025*(.15*hand+.20*hole))
    torch.testing.assert_close(v,torch.tensor(ref+[0.,1.005]),rtol=1e-6,atol=1e-10)


if __name__ == '__main__':
    test_s1()
