from pathlib import Path
import json

from decay_design import grid, OLD, PAIRS, ORDER, TABLES, START, SCREEN, CODE, digest


def test_design():
    tr=grid()
    f=Path(__file__).with_name('decayDesign53.json')
    assert digest(f)=='a5f66cb88df1d270e1be1813abe2e620007d7f6e6b927b2d0a9502f73db88a41'
    q=json.loads(f.read_bytes())
    assert q['pairs']==list(PAIRS)==[66,70,72]
    assert q['stems']=={k:t.stem for k,t in tr.items()}
    assert q['order']==['long66','history70','long70','long72','history72']
    assert [(tr[k].name,tr[k].first) for k in q['order']]==list(ORDER)
    assert q['steps']==1000*8192*32 and q['start']==START and q['code']==CODE
    assert q['reports']==OLD and sorted(q['reuse'])==sorted(OLD)
    assert len({x['model'] for x in q['reuse'].values()})==4
    assert [v['seed'] for v in q['banks']]==list(TABLES)
    assert q['banks'][0]['bank']==SCREEN and q['slots']==37530
    assert all(len(b['slots'])==5 and len(b['initial'])==8 for b in q['banks'])
    assert len({b['bank'] for b in q['banks']})==5


if __name__=='__main__':
    test_design()
    print('DECAY_DESIGN_OK')
