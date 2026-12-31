"""Sort only the rigid-contact rows that already survived Newton's default collision pipeline."""
import hashlib,inspect
from pathlib import Path
import numpy as np

FILES={'collide.py':'4baac50a19670a6ed5ec2e36c67128c54df7de5e3d7162b1f4f3f7f5025fe207',
       'contact_data.py':'eaf70e5e8ee036b0bb8d47f1be0e2948b4a69d9ae5994a3a6511bd2ba11e5a52',
       'contact_sort.py':'faae4c09a7b580be14b39484525ac65306d2adae0b7100ca6bb749f82d2ad08d'}
FIELDS=('shape0','shape1','point0','point1','offset0','offset1','normal','margin0','margin1','tids',
        'stiffness','damping','friction')


def enable(p):
    import warp as wp
    from newton._src.geometry.contact_sort import ContactSorter
    from newton._src.geometry.contact_data import contact_sort_key_layout
    files=[Path(inspect.getfile(t)) for t in (type(p),ContactSorter,contact_sort_key_layout)]
    assert {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}==FILES
    assert not p.deterministic and not p.narrow_phase.deterministic
    assert not p._matching_enabled and not p._contact_matcher and p._contact_sorter is None
    assert p._sort_key_array.shape[0]==0 and not p.model.requires_grad
    assert p.narrow_phase.global_contact_reducer.capacity==90000000
    size=p._rigid_contact_max
    assert size==5000000
    sub=p._contact_sort_sub_key_bits
    bits,split=contact_sort_key_layout(p.shape_count,sub)
    assert not split and bits>0 and sub>0 and 2*bits+sub<=63
    p._contact_sort_shape_index_bits=p._contact_sort_key_shape_index_bits=bits
    p._sort_key_array=wp.zeros(size,dtype=wp.int64,device=p.device)
    s=ContactSorter(size,key_bit_count=sub+2*bits,pair_shape_index_bits=0,
        per_contact_shape_properties=p.narrow_phase.hydroelastic_sdf is not None,
        allocate_simple_scratch=False,device=p.device)
    p._end_sorter=s
    old=p.collide
    def with_sorted_contacts(state,contacts,**kw):
        assert contacts.rigid_contact_max==size and not p.deterministic and p._contact_sorter is None
        result=old(state,contacts,**kw)
        s.sort_full(p._sort_key_array,contacts.rigid_contact_count,
                    **{k:getattr(contacts,'rigid_contact_'+k) for k in FIELDS},device=p.device)
        return result
    p.collide=with_sorted_contacts
    return p


def validate(keys,indices,old,new,sorted_keys):
    n=len(keys)
    assert n>0 and indices.shape==keys.shape==sorted_keys.shape==(n,)
    assert np.array_equal(np.argsort(keys,kind='stable'),indices)
    assert np.array_equal(sorted_keys,keys[indices])
    assert len(old)==len(new)==len(FIELDS)
    for a,b in zip(old,new,strict=True):
        assert a.shape==b.shape and a.dtype==b.dtype and a.shape[0] in (0,n)
        if len(a):
            assert a[indices].tobytes()==b.tobytes()
    assert all(len(x)==n for x in old[:10])
    return dict(n=n,moved=int((indices!=np.arange(n)).sum()),
                same_key=int((sorted_keys[1:]==sorted_keys[:-1]).sum()),
                columns=[i for i,t in enumerate(old) if len(t)>0],
                before=hashlib.sha256(b''.join(a.tobytes() for a in old)).hexdigest(),
                after=hashlib.sha256(b''.join(b.tobytes() for b in new)).hexdigest())


def verify(core):
    import warp as wp
    p,c=core.collision_pipeline,core.contacts
    s=p._end_sorter
    assert not p.deterministic and not p.narrow_phase.deterministic
    assert not p._contact_sorter and p._rigid_contact_max==c.rigid_contact_max==s._capacity==5000000
    n=int(c.rigid_contact_count.numpy().reshape(-1)[0])
    assert 0<n<=s._capacity
    def cut(x):
        if x is None or x.shape[0]==0:
            return np.zeros(0,dtype=np.float32)
        return wp.to_torch(x)[:n].cpu().numpy().copy()
    return validate(cut(p._sort_key_array),cut(s._sort_indices),
                    [cut(getattr(s,'_full_'+k+'_buf')) for k in FIELDS],
                    [cut(getattr(c,'rigid_contact_'+k)) for k in FIELDS],cut(s.sorted_keys_view))
