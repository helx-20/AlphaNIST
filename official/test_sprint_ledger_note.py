from copy import deepcopy
import json,sys
from pathlib import Path
from sprint_ledger_note import reducer,trace,report
from sprint_ledger import METHODS


def exercise(root):
    def get(f):
        return json.loads((root/f).read_bytes())
    reports=[]
    for q in (74,76):
        if q==76:
            z=get('legMetrics4000.json')
        else:
            z=dict(binary=get('priceBinary4000.json'),time=get('priceTime76.json'),
                   traffic=get('priceTraffic4000.json'),gate=get('renewGate4000.json'))
        z['selected_ages']={}
        for k in ['price','plain']:
            b=z['binary']['groups'][k]
            for r in b['ranks']:
                # Control fixtures lack age partitions. Re-use their five tasks only to exercise reduction.
                r['age_parts']=r['tasks']
            z['selected_ages'][k]=reducer(b)
            t=get(METHODS[k]+f'S{q}U4000.json')
            trace(z,t,k)
            for keys in [('traffic','groups',k,'total','raw'),('time',k,'rows',3,'end'),
                         ('selected_ages',k,3,'base'),('binary','groups',k,'all','opposite_w2')]:
                bad=deepcopy(z)
                v=bad
                for part in keys[:-1]:
                    v=v[part]
                v[keys[-1]]+=1
                try:
                    trace(bad,t,k)
                except AssertionError:
                    pass
                else:
                    raise RuntimeError(keys)
        # This local rendering test uses a copy of the old arm, never training or publishing results.
        for n in ['binary','traffic','gate']:
            g=z[n]['groups']
            g['sprint']=deepcopy(g['price'])
        z['time']['sprint']=deepcopy(z['time']['price'])
        z['selected_ages']['sprint']=deepcopy(z['selected_ages']['price'])
        z.update(seed=q,decision='fixture',limit=20,receipts={},previous={})
        reports.append(z)
        page=report(reports)
        assert '开局' in page and 'nan' not in page.lower()
        assert ('合计 | 新版' in page)==(q==76)
        assert f'sprintLedgerS{q}U4000.json' in page
    print('four controls reconciled and sixteen alterations caught')


if __name__=='__main__':
    exercise(Path(sys.argv[1]))
