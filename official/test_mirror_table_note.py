import numpy as np
from mirror_table_stats import compare
from test_mirror_table_stats import sample
from mirror_table_note import render,grade


def test():
    rng=np.random.default_rng(9393)
    stats=compare(*[sample(rng,288,k) for k in (.01,.04,.02)])
    x=dict(metrics=stats,initial=1752,receipts={k:dict(union=12345) for k in stats['details']})
    t=list(render(x))
    rows=[k for k in t if k.startswith('| ') and '[' in k]
    assert len(rows)==27 and all('[' in z and ']' in z for z in rows)
    assert grade(dict(combined=False,additional=False))=='反向的额外收益未达判据'
    assert '组合对' in grade(dict(combined=False,additional=True))
    assert sum('12,345' in z for z in t)==3
    for k in ('原风险','十档','逐槽'):
        assert len([r for r in rows if r.startswith('| '+k+' | ')])==7
    assert all(k in '\n'.join(t) for k in ('反向减独立','48 项','逐槽减十档'))
    print('Checked 24 comparisons, three decisions, separate within-table scales and counts')


if __name__=='__main__':
    test()
