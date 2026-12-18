import torch
from tensordict import TensorDict
from guard import limits, execute, EpisodeQueue
a = torch.tensor([[50.,-50.,50.,-50.,50.,-50.,50.,17.]])
b = limits('cpu',.9)
assert torch.equal(execute(a,b)[0,:7].abs(), b)
assert a[0,0] == 50 and execute(a,b)[0,-1] == 17
assert execute(a,None) is a
def pack(start, done, bad):
    n = len(done)
    return TensorDict(dict(stream=torch.arange(n)%2, idx=torch.arange(start,start+n),
                           done=torch.tensor(done).bool(),fault=torch.tensor(bad).bool()),[n])
q = EpisodeQueue()
r,d=q.release(pack(0,[0,1,0,0],[0,0,0,0]))
assert r['idx'].tolist()==[1] and d==0
r,d=q.release(pack(4,[1,0,1,1],[1,0,0,0]))
assert sorted(r['idx'].tolist())==[3,5,6,7] and d==3 and not len(q.pending)
print('PASS',b)
