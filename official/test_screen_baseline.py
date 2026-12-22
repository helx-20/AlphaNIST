"""Reject substituted tables, runs and outcome records, even at equal success."""
import copy
import json
from pathlib import Path

from search_screen import check_baseline


def run():
    d=json.loads(Path(__file__).with_name('searchScreen.json').read_text())
    c=d['training']['ordinary']
    e=d['evaluation']
    check_baseline(c,e)
    assert [r['seed'] for r in c['ranks']]==[66,67]
    assert c['model']['sha']==e['models']['ordinary']['sha']
    assert e['models']['ordinary']['success']==20240
    for address in [('c','model','sha'),('c','log'),('c','ranks',1,'initial'),
                    ('c','ranks',0,'material'),('c','start'),('c','initial_lr'),
                    ('e','bank'),('e','models','start','record'),
                    ('e','models','ordinary','record'),('e','models','ordinary_default','sha')]:
        args=copy.deepcopy(dict(c=c,e=e))
        target=args
        for key in address[:-1]:
            target=target[key]
        target[address[-1]]=None
        try:
            check_baseline(args['c'],args['e'])
        except AssertionError:
            continue
        raise AssertionError(address)
    print('BASELINE_OK')


if __name__=='__main__':
    run()
