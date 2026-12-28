import json,sys,torch
from hermite_runtime import records,folder_for
from pathlib import Path
from hashlib import sha256
from stream_read import Journal,inputs
def collect(jobs,work,root):
 torch.set_num_threads(2)
 _,_,law,_=inputs(root,work)
 folder,_=folder_for(jobs,52196)
 sig,m=records(work,'formal')
 assert sig=='be8124c49c49c63b57bb90647d800ba1c47fc95e0edafd7686354d8456e8034c'
 out=[]
 for rank in (0,1):
    p=folder/f'fit-52196-{rank}.pt'
    assert sha256(p.read_bytes()).hexdigest()==m[52196,rank]['file']
    z=torch.load(p,map_location='cpu',weights_only=True)
    j=Journal(z,law)
    count=0
    for row in z['panels']:
        t=row['t']
        if t<352: continue
        slots=j.slot[j.at(t,row['src'].numpy())]
        for key,lane in enumerate(row['src']):
            out.append(dict(rank=rank,tick=t,src=int(lane),age=int(row['ages'][key]),
                task=int(j.task[slots[key]]),weight=float(j.weight[slots[key]]),
                use=row['use'][key].tolist(),steps=z['steps'][count].tolist(),gain=z['gain'][count].tolist()))
            count+=1
    assert count==len(z['steps'])==len(z['gain'])==m[52196,rank]['union']
 return dict(input=sig,data=out)
if __name__=='__main__':
 print(json.dumps(collect(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])),allow_nan=False,separators=(',',':')))
