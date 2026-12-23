"""A swapped table, a false win, a changed screen or a changed lock must fail."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from paired_jobs import resolve,fingerprint
from test_paired_development import example
from paired_development import reference
import shutil

from trials_index import ROOT,run,followup_status


def test():
    if (ROOT/'confirmRepeat53.json').is_file():
        head=run(ROOT).splitlines()[2]
        assert '首次增益为 +0.125 个百分点' in head and '原样复现为 +0.041 个百分点' in head
        assert '首次增益尚未复现' in head

    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        assert followup_status(root,None)==''
        for f in ['choice45','confirm45','searchScreen','choiceWave4','confirmVariants52','variantStudy']:
            shutil.copyfile(ROOT/(f+'.json'),root/(f+'.json'))
        report=run(root)
        assert report.count('[未通过]')==2 and '98.973%' in report and '-36、+64' in report

        def reject(name,fn):
            path=root/(name+'.json')
            data=path.read_bytes()
            x=json.loads(data)
            fn(x)
            path.write_text(json.dumps(x))
            try:
                run(root)
                raise RuntimeError('accepted altered result')
            except AssertionError:
                pass
            path.write_bytes(data)
        reject('confirm45',lambda x:x['result'].update(passed=True))
        reject('confirm45',lambda x:x['result']['net_success'].__setitem__(0,1))
        reject('confirm45',lambda x:x['evaluations'][1].update(bank=x['evaluations'][0]['bank']))
        reject('confirmVariants52',lambda x:x['training']['m1'].update(entropy=.006))
        reject('confirmVariants52',lambda x:x['evaluations'][0]['models']['c2'].update(success=20480))
        reject('searchScreen',lambda x:x.update(extra=1))
        reject('choice45',lambda x:x.update(method='split'))
        assert report==run(root)
        base=reference(root/'confirmVariants52.json')
        cfg=resolve(13)
        data=example(base,tuple(cfg['order']))
        tests=[{} for _ in cfg['banks']]
        host=data['host']=dict(code=cfg['code'],plan=fingerprint(cfg),training={},tests=tests)
        for i,(k,job) in enumerate(cfg['jobs'].items()):
            host['training'][k]=dict(gpu=job['training_gpu'],stage=f'{i:064x}')
            for j,gpu in enumerate(job['evaluation_gpus']):
                tests[j][k]=dict(gpu=gpu,log=f'{8+4*i+j:064x}',summary='f'*64)
        (root/'timingStudy.json').write_text(json.dumps(data))
        report=run(root)
        assert '**8 个候选**' in report and report.count('98.956% | 98.973% | +27')==2
        assert '163,840' in report and report.count('[未通过]')==2
        reject('timingStudy',lambda x:x['counts']['softtime'].update(net=42))
        reject('timingStudy',lambda x:x['order'].reverse())
        reject('timingStudy',lambda x:x['host']['tests'][0]['a2'].update(gpu=4))
        reject('timingStudy',lambda x:x.update(nomination='producttime'))
        # Prevent a repeat from being recorded without a passing primary.
        (root/'choiceWave30.json').write_text('{}')
        try:
            run(root)
        except AssertionError:
            pass
        else:
            raise RuntimeError('orphaned repeat accepted')
    print('TRIAL_INDEX_OK')


if __name__=='__main__':
    test()
