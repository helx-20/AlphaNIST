"""Reconstruct the uniform no-fork denominator from the authenticated reference openings."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
import torch
from stream_read import inputs,unit,check,BANK,score_table,parent_risk,REFERENCE
from stream_evidence import reference
from hermite_runtime import folder_for,records
from fork_total import transport

PROPOSAL='a8e49b195781e40a9e1a01ef3b994c82ddcb98f17ce0081c448cd198aa3e9fd8'


def law_for(root,work):
    material,seen,law,_=inputs(root,work)
    p,q=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
    q=q.numpy()
    assert len(q)==262144 and abs(q.sum()-1.)<1.e-11 and q.min()>=.5/len(q)
    assert sha256(q.astype('<f8').tobytes()).hexdigest()==PROPOSAL
    np.testing.assert_array_equal(law[1],(p.numpy()/q).astype(np.float32))
    return material,seen,law,q


def reconstruct(jobs,root,work,mode,sig):
    binding,rec=records(work,mode)
    assert sig==binding
    data=(work/('fv94'+mode+'.json')).read_bytes()
    assert sha256(data).hexdigest()==sig
    x=np.asarray(json.loads(data)['measure'])
    material,seen,law,q=law_for(root,work)
    out=[]
    ranges=[]
    cards=[]
    folders={}
    for idx,(i,k) in enumerate(rec):
        if k==0:
            block=[]
            if idx%192==0:
                folders[idx//192]=folder_for(jobs,i)
            folder,gpus=folders[idx//192]
        v=rec[i,k]
        r,z,j,h=unit(folder,i,k,'judge',law,material,seen,gpus)
        # unit records 64 steps of births. examine separately saves the 32-step selection denominator.
        assert v['full']==h.pop('new')==r['births']
        assert v['new']==r['focus']==int(((j.start>=352)&(j.start<384)&j.on_pool).sum())
        assert all(v[key]==val for key,val in h.items())
        ref=z['reference']
        old=reference(r,ref,j)
        assert int(old[0])==v['reference']
        moved,limits=transport(ref,q)
        ranges.append(limits)
        cards.append([i,k,h['file'],int(old[0])])
        block.append(np.r_[old,moved])
        del z,ref,j
        if k==1:
            y=np.sum(block,0)
            np.testing.assert_allclose(y[:4],x[idx//2,:4],rtol=1.e-12,atol=1.e-10)
            out.append(y[4:].tolist())
            if len(out)%24==0:
                print('MATCHED',len(out),flush=True)
    assert len(cards)==2*len(out)==2*len(x)
    return dict(mode=mode,reference=binding,proposal=PROPOSAL,cards=cards,measure=out,
                limits=[min(a for a,b in ranges),max(b for a,b in ranges)])


if __name__=='__main__':
    jobs,root,work=map(Path,sys.argv[1:4])
    mode,sig=sys.argv[4:]
    torch.set_num_threads(2)
    output=reconstruct(jobs,root,work,mode,sig)
    payload=(json.dumps(output,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    path=work/('uniform94'+mode+'.json')
    if path.exists():
        assert path.read_bytes()==payload
    else:
        with path.open('xb') as f:
            f.write(payload)
    print('VERIFIED',sha256(payload).hexdigest(),len(output['cards']),flush=True)
