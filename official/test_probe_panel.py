"""Audit the 32 native records per bank and five old scale points. Does not read new outcomes."""
from pathlib import Path
import sys
import torch
from probe_panel import check,collect,confirm,analyze,ORDER,KEY,KEYS,extra


def fails(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('unexpected acceptance')


def test(root):
    assert len(KEY)==24 and len(KEYS)==24 and len(extra.KNOWN)==5
    sign='PROBE_SCALE sample evaluate.py sha stage 0.6'
    confirm(['EVAL_START',sign,'EVAL_VERIFIED'],sign)
    for other in ([],[sign]*2,[sign+' '],[sign,'MEAN_ACTIONS yes'],[sign,'DOSE_76 wrong'],['SPRINT_SCALE other']):
        fails(lambda:confirm(other,sign))
    if root is not None:
        base,tasks,prior,old,slots,series=collect(root,control=True)
        assert len(series)==29 and set(old['order'])==set(extra.KNOWN)
        # Placeholders are strictly local to this test. All checked contrasts use observed rows.
        for mode,m,t in ORDER:
            if (mode,m,t) not in series:
                assert mode=='scaled' and KEY[m,t] in extra.ACTIVE
                series[mode,m,t]=series['native',m,t]
        a=analyze(series,slots)
        check(a,base,tasks,prior)
        for tag in ('overall_sprint_plain_native_slope','rj45_sprint_plain_native_shift','overall_sprint_price_scaled_80'):
            row=a['supplement']['items'][tag]
            row['se']+=1.
            fails(lambda:check(a,base,tasks,prior))
            row['se']-=1.
        print('PROBE_CONTROL_OK',len(base['order']),len(old['order']))
    print('PROBE_PANEL_OK')


if __name__=='__main__':
    torch.set_num_threads(2)
    test(Path(sys.argv[1]) if len(sys.argv)==2 else None)
