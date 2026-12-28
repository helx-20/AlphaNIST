from balance_gram import cross
import torch


def main():
    torch.manual_seed(108)
    a=torch.randn(13,2,3,47)
    for i,r in enumerate(cross(a)):
        def check(field,t):
            torch.testing.assert_close(torch.tensor(r[field],dtype=torch.float64),t,rtol=1e-10,atol=1e-10)
        b=a.double()
        check('self',b[i]@b[i].transpose(-1,-2))
        check('other',sum(b[i]@u.transpose(-1,-2) for j,u in enumerate(b) if i!=j))
    print('all row and off-diagonal sums verified')


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
