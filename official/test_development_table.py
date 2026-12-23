"""Check published five-bank summaries and refuse inconsistent counts."""
import json
from development_table import ROOT,render,checked


def test():
    assert render()==(ROOT/'DEVELOPMENT_CN.md').read_text()
    raw=(ROOT/'develop9.json').read_bytes()
    changes=[lambda x:[r['models']['band'].pop('record') for r in x['records']],
             lambda x:x['records'][0]['models']['band'].update(record='0123'),
             lambda x:x['records'][1]['models']['band'].update(record='x'*64),
             lambda x:x['records'][2]['models']['band'].update(record=x['records'][4]['models']['ordinary']['record']),
             lambda x:x['totals']['ordinary'].update(success=101331),
             lambda x:x.update(machine='original'),
             lambda x:x['records'].reverse(),
             lambda x:x['records'][0]['initial'].reverse(),
             lambda x:x['records'][1].update(bank='a'*64),
             lambda x:x['records'][2]['slots'].reverse(),
             lambda x:x['records'][3]['models']['band'].update(success=0),
             lambda x:x.update(manifest='a'*64),
             lambda x:x['contrasts']['band']['by_bank'].__setitem__(1,999),
             lambda x:x['contrasts']['band']['by_task'].__setitem__(2,999),
             lambda x:x['contrasts']['band'].update(wins=0),
             lambda x:x['training']['band'].update(sha='0'*64)]
    for fn in changes:
        z=json.loads(raw)
        fn(z)
        try:
            checked(z,9)
        except AssertionError:
            continue
        raise AssertionError('invalid result accepted')
    print('DEVELOPMENT_TABLE_OK')


if __name__=='__main__':
    test()
