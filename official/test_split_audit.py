"""Exact terminal and step reconciliation for asynchronous splits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from split_plan import plan, transfer
from split_audit import SplitAudit


def test():
    g = torch.Generator().manual_seed(7)
    n = 500
    with TemporaryDirectory() as tmp, torch.inference_mode():
        p = str(Path(tmp)/'pairs')
        a = SplitAudit(n, 'cpu', p)
        b = SplitAudit(n, 'cpu')
        task = torch.arange(n)%5
        age = torch.arange(n)%31
        w = torch.ones(n)
        last = -age
        expected = []
        who = {}
        total = torch.zeros(3,5,3,dtype=torch.long)
        for t in range(150):
            if t % 3 == 0:
                scores = torch.rand(n, generator=g)
                src, dst, keep = plan(task, age, w, scores, g)
                a.open(t,task,age,scores,src,dst,keep)
                b.open(t,task,age,scores,src,dst,keep)
                for x,y,z in zip(src.tolist(),dst.tolist(),keep.tolist()):
                    record = [t, int(task[x]), int(age[x]), int(age[y]), int(age[z]),
                              float(scores[x]), float(scores[y]), float(scores[z])]
                    for j,v in enumerate((x,y,z)):
                        assert v not in who
                        who[v] = (len(expected), j)
                    expected.append([record, [0,0,0]])
                transfer(w,last,src,dst,keep)
                age[dst] = age[src]
            done = torch.rand(n,generator=g)<.15
            fail = done & (torch.rand(n,generator=g)<.37)
            a.add(t+1,task,w,done,fail)
            b.add(t+1,task,w,done,fail)
            for k, weight in enumerate((.5,1.,2.)):
                mask = (w == weight)
                for j,m in enumerate((mask,mask & done,mask & fail)):
                    total[k,:,j] += torch.bincount(task[m],minlength=5)
            for lane in done.nonzero().flatten().tolist():
                if lane in who:
                    i,j = who.pop(lane)
                    expected[i][1][j] = 2*(t+1)+int(fail[lane])
            w[done]=1
            age+=1
            age[done]=0
            task[done]=torch.randint(5,(int(done.sum()),),generator=g)
            if (t+1) % 50 == 0:
                for audit in (a,b):
                    assert torch.equal(total,audit.bucket.view(3,5,3))
                    audit.flush(t+1,False,False)
                total.zero_()
        assert len(expected)>1365
        a.save(150,0)
        row=torch.load(p+'-0.pt',weights_only=True)
        assert row['ticks']==150 and row['rank']==0
        assert row['events'].tolist()==[r[0] for r in expected]
        assert row['end'].tolist()==[r[1] for r in expected]
        assert sum(e==0 for _,r in expected for e in r)==len(who)
        assert len(b.events)==0
        SplitAudit(n,'cpu',p).save(150,1)
        empty=torch.load(p+'-1.pt',weights_only=True)
        assert empty['events'].shape==(0,8) and empty['end'].shape==(0,3)

if __name__=='__main__':
    test()
    print('PASS')
