from pathlib import Path
import sys,torch,numpy as np,json
from stream_read import inputs,score_table,check,BANK,parent_risk,REFERENCE
from fixed_laws import valid,read,OLD,NEW,SLOT,stamp

def collect(root,work):
    _,_,active,_=inputs(root,work)
    cells=check(root,BANK)['cells']
    p,q=score_table(cells,parent_risk(root,'growplain',REFERENCE)['scores'])
    np.testing.assert_array_equal(active[2],cells.numpy()%5)
    np.testing.assert_array_equal(active[1],(p/q).float().numpy())
    d={}
    for key,prob in [('current',valid(q.numpy(),OLD)),('ten',read(work,'ten')),('slot',read(work,'slot'))]:
        mass=[]
        minimum=[]
        counts=[]
        for k in range(5):
            z=prob[active[2]==k]
            counts.append(len(z))
            mass.append(float(z.sum()))
            minimum.append(float(len(prob)*z.min()))
        assert sum(counts)==262144 and abs(sum(mass)-1)<3.e-11 and min(minimum)>=.5
        d[key]=dict(law=stamp(prob),mass=mass,minimum=minimum,counts=counts)
    return d

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))
