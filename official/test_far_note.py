"""Verify native and scaled reports with synthetic paired outcomes."""
from far_note import note,AGES,CODES,ENDS,np,json
from far_stats import analyze,counts


def test():
    rng=np.random.default_rng(22679)
    slots=rng.integers(0,8,size=(5,5,4096))
    y=rng.integers(0,6,size=(9,5,5,4096,5),dtype=np.int8)
    def by(v):
        return {m:counts(v[...,j]).tolist() for j,m in enumerate(CODES)}
    for scaled in (True,False):
        d=analyze(y[-1:] if scaled else y,slots,scaled,100)
        d.update(draws=5000,slots=37530)
        obj=dict(secondary=d,counts=by(y[-1])) if scaled else dict(**d,causes=ENDS,
                    counts={k:by(v) for k,v in zip(AGES,y,strict=True)})
        s=note(json.loads(json.dumps(obj)),scaled)
        assert '16 毫米销' in s and ('两项均通过' in s or '未能同时' in s)==(not scaled)
        assert ('| 96 |' in s)==(not scaled)
        assert '| 100 |' in s and ('| 89 |' in s)==(not scaled)
        assert f'{(y[-1,...,-1]==0).sum()/1024:.4f}%' in s
        assert f"{d['changes'][100][0]:+d} | {d['changes'][100][6]:+d}" in s


if __name__=='__main__':
    test()
