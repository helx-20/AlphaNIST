import copy
import numpy as np
from gae_note import verify,render,CODE,POLICY,LAM,inference
from gae_stats import pack


def sample():
    gen=np.random.default_rng(1221)
    m=gen.normal(size=(2,3,192,11))+.08
    m[:,2]-=.25
    mat=m.reshape(2,-1,11)
    pairs=pack((mat@mat.transpose(0,2,1)).reshape(2,3,192,3,192))
    rows=[]
    blocks=[]
    records=[]
    for i in range(288):
        rec=dict(index=52100+i,policy=POLICY,code='sig',binding='base',lam=LAM,vector=str(i),
                 center=None if i<96 else 'center',cards=[])
        for j in range(2):
            key=f'{i}-{j}'
            r=dict(rank=j,count=60,steps=3000,tape=key,raw=[100.,30.],gap=1.e-7,mass=2893.)
            u=gen.uniform(50.,120.,size=(2,3)) if i>=96 else np.zeros((2,3))
            r['variance']=u.tolist()
            rec['cards'].append(r)
            records.append(dict(reference=60,index=i+52100,rank=j,rows=dict(reference=dict(paths=60,rows=3000,sha=key))))
        blocks.append(rec)
        if i>=96:
            rows.append([120,6000,*np.sum([b['variance'] for b in rec['cards']],axis=0).ravel().tolist()])
    d=dict(version=CODE,policy=POLICY,code='sig',reference='base',mode='formal',lam=LAM,
           scheduled=[[52100,52148],[52148,52196],[52196,52388]],blocks=blocks,max_gap=1.e-7,
           rows=rows,center='center',pairs=pairs,stats=inference(np.array(rows),pairs,61))
    ref=dict(mode='formal',count=288,version=CODE,policy=POLICY,records=records,measure=[[120,6000,200.,60.]]*288)
    return d,ref


if __name__=='__main__':
    d,r=sample()
    verify(d,r,'base',61)
    s=render(d,[('a.json','b')])
    assert '34 项' in s and '23,040' in s
    for j in range(5):
        x=copy.deepcopy(d)
        if j==0:
            x['blocks'][272]['cards'][1]['tape']='wrong'
        if j==1:
            x['blocks'][80]['center']='wrong'
        if j==2:
            x['pairs'][1,0,4]*=2.
        if j==3:
            x['stats']['scales']['raw']['zero_c']['value']+=1.e-5
        if j==4:
            x['rows'][2][3]+=1.
        try:
            verify(x,r,'base',61)
        except AssertionError:
            continue
        raise AssertionError(j)
    print('GAE_NOTE_OK')
