"""Read original trials independently, using named success differences and explicit slot indices."""
import numpy as np
import sys,json
from pathlib import Path

def run(root,report):
    x=json.loads(report.read_bytes())
    assert x['draws']==5000 and x['seed']==140002
    rng=np.random.default_rng(140002)
    boot=np.zeros((5000,12))
    total=np.zeros((5,12,4))
    n=0
    for rec in x['records']:
        bank=root/'fiveBanks'/str(rec['seed'])
        y={}
        key=None
        for name in sorted(rec['models']):
            data=json.loads((bank/(name+'.json')).read_bytes())['trials']
            slot=np.array([z['slots'] for z in data]).reshape(8,5,512).swapaxes(0,1).reshape(5,-1)
            if key is None:key=slot
            assert np.array_equal(slot,key)
            assert all(z['flags']==['abnormal','assembly_contact_force','oob','success','time_out'] for z in data)
            a,b,c,d,e=np.array([z['outcome'] for z in data]).reshape(8,5,512,5).swapaxes(0,1).reshape(5,-1,5).astype(bool).transpose(2,0,1)
            cols=[d&~a&~b&~c,b,(a|c)&~b,e&~a&~b&~c&~d]
            y[name]=np.stack(cols,-1).astype(float)
            assert (y[name].sum(-1)==1).all()
        p,q=y['quietfive113'],y['nativegdnah114']
        a=y['crossoldall114']-p
        b=q-y['crossnewall114']
        c=y['crossoldfour114']-p
        d=q-y['crossnewfour114']
        mean=(a+b)/2
        four=(c+d)/2
        delta=np.stack([q-p,a,b,mean,q-p-mean,b-a,c,d,four,q-p-four,d-c,mean-four],axis=2)
        total+=delta.sum(1)
        for z,s in zip(delta[:,:,:,0],key,strict=True):
            keys,ids,mass=np.unique(s,return_inverse=True,return_counts=True)
            n+=len(keys)
            values=np.zeros((len(keys),12))
            np.add.at(values,ids,z)
            # Resample slot indices directly with each trial's multiplicity retained.
            for j in range(0,5000,200):
                take=rng.integers(len(keys),size=(200,len(keys)))
                den=mass[take].sum(1)
                for k in range(12):
                    boot[j:j+200,k]+=(values[:,k][take].sum(1)/den)*4
    assert n==37530 and np.array_equal(total,x['by_task'])
    assert np.array_equal(total.sum(0),[x['whole'][k] for k in x['columns']])
    mu=total.sum(0)[:,0]/1024
    sd=boot.std(0,ddof=1)
    critical=np.quantile((abs(boot-mu)/sd).max(1),.95)
    ci=mu[:,None]+sd[:,None]*np.array([-1.,1.])*critical
    reported=np.array([x['items'][k]['joint'] for k in x['columns']])
    assert abs(critical-x['critical'])<1e-9 and np.max(abs(ci-reported))<1e-10
    print('30 files, 37530 clusters, 12 contrasts, joint multiplier',critical,'maximum endpoint delta',np.max(abs(ci-reported)))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
