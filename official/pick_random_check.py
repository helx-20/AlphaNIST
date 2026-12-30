"""Keep the sealed shuffle, skipping only unused comparisons to balanced partitions on ordinary updates."""
from textwrap import indent
from dense_build import edit


def window(s,a,b):
    text=s.decode()
    assert text.count(a)==text.count(b)==1 and text.index(a)<text.index(b)
    return text[text.index(a):text.index(b)]


def random_only(train,proof):
    rf='packet_rollout.py'
    af='packet_replay.py'
    before={**train}
    checks={**proof}
    old=window(train[rf],'        raw=[]','        assert all(p._version')
    assert 'partitions(feat,dim,seed+10)' in old
    audit='step==1 or self.trial.updates<=36 or step%100==0'
    new=f"""        assert self.method=='shuffle'
        selected=shuffle_order(seed,N)
        if {audit}:
"""+indent(old,'    ')+"""            assert np.array_equal(orders['shuffle'],selected)
        else:
            orders={'shuffle':selected}
            err=score=dim=None
"""
    perm="""def shuffle_order(seed,n):
    assert type(seed)==int and n>0
    return np.random.default_rng(seed+10).permutation(4*n).reshape(4,n)


"""
    edit(train,rf,(old,new),("def counts(",perm+"def counts("),
         ('        plan=Feature(alg.actor)\n',''),
         ('            raw=[]','            plan=Feature(alg.actor)\n            raw=[]'))
    # Verify every actual order, use of the selected block and group totals. No sentinel projection values.
    old=window(proof[af],"    assert len(row['error'])","    if u<=1 or u%100==0:")
    cols=old.splitlines(keepends=True)
    assert len(cols)==5 and "'avg','sd','mass','weight'" in cols[1]
    always=cols.pop(1)
    new=always+"    if u==1 or pilot or u%100==0:\n"+indent(''.join(cols),'    ')+"""    else:
        assert all(row[k] is None for k in ('dim','scores','error'))
"""
    edit(proof,af,('verify_step(row,method,rank,u,n=4096):','verify_step(row,method,rank,u,n=4096,pilot=False):'),
         (old,new),("verify_step(row,book['method'],rank,j+1,n)","verify_step(row,book['method'],rank,j+1,n,pilot=updates==36)"),
         ("worst_projection=max(max(x['error']) for x in book['rows']))",
          """projection_updates=[x['step'] for x in book['rows'] if x['error'] is not None],
                worst_projection=max(max(x['error']) for x in book['rows'] if x['error'] is not None))"""))
    assert {k for k in train if train[k]!=before[k]}=={rf}
    assert {k for k in proof if proof[k]!=checks[k]}=={af}
    assert train[rf].split(b'        order=orders[self.method]')[1]==before[rf].split(b'        order=orders[self.method]')[1]
    for data,name in ((train,rf),(proof,af)):
        compile(data[name],name,'exec')
    return train,proof
