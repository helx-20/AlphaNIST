"""Counts of failure terminals, on an update and on the common 100-update grid."""
from ast import literal_eval
import numpy as np


def variation(series):
    z=np.asarray(series,dtype=np.float64)
    assert z.ndim==1 and len(z) and np.isfinite(z).all()
    mean=float(z.mean())
    sd=float(z.std(ddof=0))
    return dict(n=len(z),mean=mean,sd=sd,cv=sd/mean if mean else None)


def extremes(lower, total):
    """Bounds when only block totals of simultaneous failures and successes are available."""
    lower=np.asarray(lower,dtype=np.int64)
    assert (lower>=0).all() and total>=lower.sum()
    spread=lower.copy()
    flat=lower.copy()
    extra=int(total-lower.sum())
    # Unit costs of the convex sum of squares are increasing in the current count.
    for _ in range(extra):
        flat[flat.argmin()]+=1
    spread[spread.argmax()]+=extra
    return flat,spread


def bounds(base, totals):
    # Per-block means are fixed. Simultaneous extrema also bound the pooled CV.
    minima,maxima=zip(*(extremes(x,v) for x,v in zip(base,totals,strict=True)))
    return dict(simultaneous=int(np.sum(totals)-np.sum(base)),
                minimum=variation(np.concatenate(minima)),maximum=variation(np.concatenate(maxima)))


def summarize(log, row, mode, *,updates=1000):
    assert updates in (1000,2000)
    blocks=updates//100
    windows=row['windows']
    observed=np.array([w['failed'] for w in windows])
    appearances=np.array([w['failed_terminal_appearances'] for w in windows])
    assert len(windows)==blocks and (appearances%5==0).all()
    assert observed.sum()==row['all']['failed'] and appearances.sum()==row['all']['failed_terminal_appearances']
    lines=log.read_text().splitlines()
    audits=[s.split(' lr ')[0].split(' ',2)[1:] for s in lines if s.startswith('AUDIT ')]
    assert [int(t) for t,_ in audits]==list(range(32,updates*32+1,32))
    counts=np.array([literal_eval(v) for _,v in audits])
    # AUDIT gives binary successes before the override by safety failures.
    x=np.diff(counts[:,1]-counts[:,3],prepend=0).reshape(blocks,100)
    assert (x>=0).all() and (x.sum(1)<=observed).all()
    result=dict(raw_windows=variation(observed),drawn_windows_one_epoch=variation(appearances/5))
    records=[s.split(' ',2)[1:] for s in lines if s.startswith('RISK_TRACE ')]
    if mode=='control':
        assert not records and np.array_equal(appearances,5*observed)
        result.update(unique_terminals=int(observed.sum()),repeated_presentations_one_epoch=0,
                      absent_terminals=0,update_bounds=bounds(x,observed),
                      after_first_100_bounds=bounds(x[1:],observed[1:]))
        return result
    assert mode in ('split','guided','tree')
    assert [int(t) for t,_ in records]==list(range(3200,updates*32+1,3200))
    data=np.array([literal_eval(v) for _,v in records])
    assert data.shape==(blocks,100,4) and np.isfinite(data).all() and (data>=0).all()
    raw,draws,unique,expected=np.moveaxis(data,2,0)
    assert np.array_equal(data[:,:,:3],data[:,:,:3].astype(int))
    assert (draws%5==0).all() and (unique<=raw).all() and (unique<=draws/5).all()
    assert (x<=raw).all() and np.array_equal(raw.sum(1),observed)
    assert np.array_equal(draws.sum(1),appearances)
    one=draws/5
    def series(sl):
        return {name:variation(y[sl].flatten()) for name,y in [
            ('raw',raw),('drawn_one_epoch',one),('unique',unique),('expected_one_epoch',expected)]}
    result.update(unique_terminals=int(unique.sum()),repeated_presentations_one_epoch=int((one-unique).sum()),
                  absent_terminals=int((raw-unique).sum()),conditional_expected_one_epoch=float(expected.sum()),
                  update=series(slice(None)),after_first_100=series(slice(1,None)),
                  draw_minus_expected_rmse=float(np.sqrt(np.mean((one-expected)**2))))
    assert result['unique_terminals']+result['absent_terminals']==observed.sum()
    assert 5*(result['unique_terminals']+result['repeated_presentations_one_epoch'])==appearances.sum()
    return result
