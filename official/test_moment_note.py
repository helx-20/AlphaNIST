"""Use the public aggregates only. Reject an altered fit, paired row or bootstrap interval."""
import json,sys
from pathlib import Path
from moment_note import verify


def main(base,mode):
    obj=json.loads((base/f'moment76{mode}.json').read_bytes())
    verify(base,obj)
    def bad(row,k):
        save=row[k]
        row[k]=save+max(1.,abs(save)*.01)
        try:
            verify(base,obj)
        except AssertionError:
            pass
        else:
            raise RuntimeError('tampered report accepted')
        finally:
            row[k]=save
    bad(obj['model']['bins'][0],'new')
    data=obj['data']['review']
    bad(data['totals'][18],3)
    bad(data['totals'][18],11)
    bad(data['comparison']['differences']['fitted_minus_current']['raw']['joint'],1)
    if 'holdout' in obj['data']:
        bad(obj['data']['holdout']['influence']['bins'][1],'n')
    print(mode,'moment report, fitted table, batch totals, joint intervals and negative tests passed')


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
