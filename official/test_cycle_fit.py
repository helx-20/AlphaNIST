import torch
from cycle_fit import pool,compare,short


def main():
    data=[dict(vector=torch.tensor([1.,3.,4.],dtype=torch.double),time=47.),
          dict(vector=torch.tensor([2.,.25,9.],dtype=torch.double),time=53.)]
    acc,t=pool(data)
    assert t==100.
    assert torch.equal(acc,torch.tensor([.03,.0325,.13],dtype=torch.double))
    compare(data,data)
    try:
        compare(data,data[::-1])
        raise ValueError("mismatch allowed")
    except AssertionError:
        pass
    summary=short(dict(centers=[acc,2*acc],times=[99.,100.],tables={}))
    assert abs(summary['cosine']-1.)<1.e-10
    print("fixed center ratios and field checks passed")


if __name__=='__main__':
    main()
