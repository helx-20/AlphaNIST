"""A swapped table, a false win, a changed screen or a changed lock must fail."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

from trials_index import ROOT,run


def test():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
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
    print('TRIAL_INDEX_OK')


if __name__=='__main__':
    test()
