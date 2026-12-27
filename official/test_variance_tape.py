"""Inspect a reset, a crossing pair, a same-lane later pair and partial copied prefixes."""
from types import SimpleNamespace
import torch
from variance_tape import pack_paths,collect,WIDTH,export
from stream_order import FIRST,FULL
from tempfile import TemporaryDirectory
from pathlib import Path


def exercise():
    # First segment 352..383, second 384..415. The same physical source has two independent copies.
    st=SimpleNamespace()
    common=torch.arange(32,dtype=torch.float32)[:,None,None].expand(-1,FULL,-1)
    st.observations={k:common.expand(-1,-1,n) for k,n in (('policy',150),('perception',2304))}
    st.actions=(common+8).expand(-1,-1,8)
    st.distribution_params=(common.expand_as(st.actions),torch.ones_like(common).expand_as(st.actions))
    st.values=common
    clock=torch.tensor([360,360,376,376])
    before=torch.tensor([15,15,31,31])
    lanes=torch.tensor([4,7,4,8])
    length=torch.tensor([29,1,13,10])
    ref=dict(lane=torch.tensor([0,0]),birth=torch.tensor([352,369]),steps=torch.tensor([17,47]))
    rows={}
    for t in (352,384):
        ticks=torch.arange(t,t+32)
        age=(ticks[:,None]-342).expand(32,FULL).clone()
        age[:,0]=torch.where(ticks>=369,ticks-369,ticks-352)
        age[:,4]=ticks-345
        age[ticks>=360,7]=ticks[ticks>=360]-345
        age[ticks>=376,8]=ticks[ticks>=376]-345
        st.dones=torch.zeros((32,FULL,1),dtype=torch.bool)
        if t==352:
            st.dones[16,0]=st.dones[8,7]=True
            running=torch.ones(4,dtype=torch.bool)
        else:
            st.dones[4,4]=st.dones[1,8]=st.dones[31,0]=True
            running=torch.tensor([1,0,1,1],dtype=torch.bool)
        adv=(torch.arange(FULL)+t).float()[None,:].expand(32,FULL)
        keys,mats=pack_paths(t,st,adv,age,torch.tensor([0]),clock,before,lanes,running)
        for key,b in zip(keys,mats,strict=True):
            rows.setdefault(key,[]).append(b)
        if t==352:
            age[8,7]+=1
            try:
                pack_paths(t,st,adv,age,torch.tensor([0]),clock,before,lanes,running)
            except AssertionError:
                pass
            else:
                raise AssertionError('missed a corrupt copy age')
    base,pair=collect(rows,ref,clock,before,length)
    assert pair['span'].tolist()==[37,9,37,34] and pair['prefix'].tolist()==[8,8,24,24]
    assert base['rows'].shape==(64,WIDTH) and base['keys'].tolist()==[FIRST*FULL,369*FULL]
    assert WIDTH==2482 and pair['rows'].shape==(117,WIDTH)
    r=pair['rows'].split(pair['span'].tolist())
    assert torch.equal(r[0],r[2]) and r[1][0,-3]==7 and r[1][0,-1]==359
    assert r[-1][24,2454]==32 and r[-1][24,2462]==24 and r[-1][24,2470]==1
    with TemporaryDirectory() as folder:
        obj=dict(tapes=(base,pair))
        record=export(folder,100,1,obj)
        for key,original in zip(('reference','pairs'),(base,pair)):
            path=Path(folder)/f'rows-{key}-100-1.pt'
            saved=torch.load(path,weights_only=True)
            assert set(saved)==set(original) and all(torch.equal(v,original[k]) for k,v in saved.items())
            meta=record['rows'][key]
            assert meta['bytes']==path.stat().st_size and meta['rows']==len(saved['rows'])
        assert sorted(obj)==['tape_info']
    empty=torch.empty(0,dtype=torch.long)
    a,b=collect({},dict(lane=empty,birth=empty,steps=empty),empty,empty,empty)
    assert a['rows'].shape==b['rows'].shape==(0,WIDTH)


if __name__=='__main__':
    torch.set_num_threads(1)
    exercise()
    print('VARIANCE_TAPE_OK')
