"""Verify both unscaled high-score parents and limit the variant to explicit data changes."""
from clean_high import *
import tempfile


def test(w,root):
    torch.set_num_threads(1)
    rejects=0
    for i,p in enumerate(PARENTS):
        src=source(root,p)
        assert src['count']==p['obs'] and src['adam']==(p['time']+1)*20
        assert str(p['time']) in p['ck'] and p['lr']>0.
        assert p['stepsPer']*p['updates']==128000
        for k in ('time','seed','lr','obs','sha','watermark','ck','stepsPer','updates','source'):
            d=p.copy()
            d[k]='bad' if type(p[k])==str else p[k]+1
            for use in (False,True):
                try:config(w,Path(__file__).parent,use,d)
                except AssertionError:rejects+=1
                else:raise AssertionError(k)
        for use in (False,True):
            files,reader,label=config(w,Path(__file__).parent,use,p)
            assert label==('gs' if use else 'b')+p['short']
            ref='gsa' if use else 'a'
            old=sealed(w/('clean130'+ref),'version.sha',PREV[ref][0])
            diffs={n for n in files if files[n]!=old.get(n)}
            frozen={'core/pool_schedule.py','core/search_trial.py','core/pool_runtime.py','core/clean_ancestor.py'}
            if use:frozen.update({'core/prefix_order.py','core/global_draw.py'})
            assert diffs==frozen
            assert p['sha'] in files['core/clean_ancestor.py']
            assert p['sha'] in reader['clean_review.py']
            assert str(src['adam']) in reader['clean_review.py']
            assert str(p['obs']) in files['core/pool_schedule.py']
            assert f"S{p['seed']}U" in reader['clean_snapshot.py']
            assert f"S{p['seed']}U" in reader['clean_review.py']
            for f in ('core/pool_runtime.py','core/pool_schedule.py','core/search_trial.py',
                      'core/risk_draw.py','core/commit_guard.py','core/train.py'):
                txt=files[f]
                assert not re.search(r'\b(?:80|81|910080|1680020|16515203072|84000|84001)\b|S80U',txt)
            if use:
                assert 'from prefix_order import layout,metrics' in files['core/global_draw.py']
                assert 'from global_quota import quota,weights' in files['core/global_draw.py']
                assert str(910000+p['seed']) in reader['clean_review.py']
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)/'check'
                h=write(d,reader,'files.sha')
                bad=d/'clean_snapshot.py'
                bad.write_bytes(bad.read_bytes()+b'\n')
                try:sealed(d,'files.sha',h)
                except AssertionError:rejects+=1
                else:raise AssertionError('changed reader')
    assert rejects==44
    print('PASS: two original parents, four training entries and 44 negative controls')


if __name__=='__main__':
    test(Path(sys.argv[1]),Path(sys.argv[2]))
