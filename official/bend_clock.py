"""Link selected and omitted failures to the same complete adaptive restart history."""
import numpy as np
import torch


def packed(bank):
    """Keep sparse local terminal indices. Store on CPU outside the training inputs."""
    f = bank['failed']
    h = bank['audit_safe']
    assert f.shape == h.shape and f.ndim == 2 and f.dtype == h.dtype == torch.bool
    assert f.shape[0] % 4 == 0 and f.shape[1] == 32
    n = f.shape[0] // 4
    def chronological(x):
        return x.reshape(4, n, 32).transpose(1, 2).reshape(-1)
    fail = chronological(f)
    unsafe = chronological(h)
    done = chronological(bank['dones']).bool()
    assert not (fail & ~done).any() and not (unsafe & ~fail).any()
    assert fail.device.type == 'cpu'
    ids = torch.where(fail)[0]
    # Only nonzero labels use space. The terminal reset log independently supplies all done rows.
    assert len(fail) < 2**30
    return (2 * ids + unsafe[ids].long()).to(torch.int32)


def unpack(payload, done, take, index, safety):
    assert payload.dtype == torch.int32 and payload.ndim == 1 and payload.device.type == 'cpu'
    x = payload.numpy().astype(np.int64)
    ids, hard = x // 2, (x % 2).astype(bool)
    assert np.all(np.diff(ids) > 0) and (ids >= 0).all() and (ids < take.size).all()
    assert np.isin(ids, done).all()
    selected = take.ravel()[ids]
    np.testing.assert_array_equal(ids[selected], index)
    np.testing.assert_array_equal(hard[selected], safety)
    return ids, hard


def block(check, t, cut, roots, slots, age, all_bad, unsafe):
    n = check.n
    assert roots.shape == slots.shape == age.shape == (128, n)
    # Prior clock is read just before the action, and changes only at a reset.
    prior = np.empty_like(age)
    limits = np.searchsorted(all_bad, np.arange(129) * n)
    for i in range(128):
        k = t + i
        ix = slice(cut[k], cut[k+1])
        lane = check.at[ix] % n
        np.testing.assert_array_equal(roots[i, lane], check.at[ix])
        check.before(k, ix, lane, slots[i], age[i])
        prior[i] = check.offset
        s = slice(limits[i], limits[i+1])
        check.close(k, slice(cut[k+1], cut[k+2]), slots[i], age[i], all_bad[s] % n, unsafe[s])
    return prior


def insert_replay(source, random):
    """Specialize the sealed W replay. Independently check all rejected and retained outcomes."""
    from dense_build import edit
    file = 'wpick_replay.py'
    edit(source, file, ('rank=seed-82', 'rank=seed-94'),
         ('1<=u<=2000', '1<=u<=4000'), ('[118840,u+2000,rank]', '[118840,u+28000,rank]'),
         ("method=='focus'", "method=='uniform'" if random else "method=='focus'"),
         ('    selected=0', """    from clock_check import Check
    from bend_clock import unpack,block
    check=Check(tape['recovery'],seed,n,tasks,at,labels,True)
    check.ticks=steps
    selected=0
    selected_restart=np.zeros((2,2,3),dtype=np.int64)"""),
         ('        assert np.array_equal(w[piece],fixed.ravel()[ix]) and (age.ravel()[ix][safety[piece]==0]==349).all()',
        """        np.testing.assert_array_equal(w[piece],fixed.ravel()[ix])
        bad,unsafe=unpack(row['lost'],done,take,ix,safety[piece])
        prior=block(check,t,cut,a,b,age,bad,unsafe)
        np.testing.assert_array_equal(np.bincount(5*group.ravel()[bad]+tasks[b.ravel()[bad]],
                                      minlength=10).reshape(2,5),by[:,1])
        # Each cell counts physical steps, failures and safety failures.
        dest=2*group.ravel()+(prior.ravel()>0)
        for col,where in enumerate((slice(None),bad,bad[unsafe])):
            selected_restart[:,:,col]+=np.bincount(dest[where],minlength=4).reshape(2,2)"""),
         ('        np.add.at(counts[:,2],b.ravel()[ix],1)', '        np.add.at(counts[:,2],b.ravel()[bad],1)'),
         ('        np.add.at(counts[:,3],b.ravel()[ix],safety[piece].astype(int))',
          '        np.add.at(counts[:,3],b.ravel()[bad],unsafe.astype(int))'),
         ("            np.testing.assert_array_equal(m[:,[0,1,2,3,6,7,8]],np.stack([dx+t*n,a.ravel()[dx],",
          "            np.testing.assert_array_equal(m[:,[0,1,2,3,6,7,8,9]],np.stack([dx+t*n,a.ravel()[dx],"),
         ("                np.full(len(dx),12)],axis=1))", "                np.full(len(dx),12),prior.ravel()[dx]],axis=1))"),
         ('            recorded[ix]=2-safety[piece].astype(int)', '            recorded[bad]=2-unsafe.astype(int)'),
         ('            assert np.array_equal(m[q,5],recorded[dx[q]])', '            assert np.array_equal(m[:,5],recorded[dx])'),
         ('    np.testing.assert_array_equal(counts[:,:2],views[1,:,:2])', """    np.testing.assert_array_equal(counts,views[1,:,:4])
    assert selected_restart[0,:,0].sum()==updates*32*n
    assert selected_restart[0,:,1].sum()==len(index)
    assert selected_restart[0,:,2].sum()==safety.sum()
    assert selected_restart[:,1,0].sum()==check.bucket[2,:,0].sum()
    assert selected_restart[:,1,1].sum()==check.bucket[2,:,3:].sum()
    assert selected_restart[:,1,2].sum()==check.bucket[2,:,3].sum()"""),
         ('    return dict(steps=int(steps*n),by_task=full.tolist(),selected=int(selected_steps.sum()),',
          """    return dict(recovery=check.report(),crossed=selected_restart.tolist(),
                steps=int(steps*n),by_task=full.tolist(),selected=int(selected_steps.sum()),"""))
    if random:
        body = source[file].decode()
        begin, end = body.index('    interior='), body.index('    # Independent implementation:')
        edit(source, file, (body[begin:end], '    np.testing.assert_array_equal(q, np.full(4*n,.25))\n'))
