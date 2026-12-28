"""The first real point repeated and task failures regrouped under signed changes."""
import json
from pathlib import Path
from dense_stage_note import AGED,task_rows


def main():
    v=json.loads(Path('densePoint85.json').read_bytes())
    z={k:v['totals'][n] for k,n in zip(('P','M','D'),v['order'][1:],strict=True)}
    records={(k,a):t for k,t in z.items() for a in AGED}
    for k,net,plug in [('M',-37,-75),('D',20,-38)]:
        rows=task_rows(records,k,'P')
        assert len(rows)==5
        for a,t in rows:
            scale=1 if a!='合计' else 4
            assert t.sum()==net*scale and t[4]==plug*scale
    z['M']['timeout'][2]+=1
    try:
        task_rows(records,'M','P')
    except AssertionError:
        print('P85/M85/D85 contrasts, repetitions, inconsistent timeout rejected')
        return
    raise AssertionError('should reject')


if __name__=='__main__':
    main()
