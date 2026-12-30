"""Exercise reporting on artificial transitions and reject inconsistent counts."""
import copy,contextlib,io,json,sys
from pathlib import Path
from road_cases_note import checked,display,AGES


def test(path):
    base=checked(json.loads(path.read_bytes()),100)
    hist={}
    for t in AGES:
        d=copy.deepcopy(base)
        d['age']=t
        d['source']=[str(t)+'-'+v for v in d['source']]
        hist[t]=d
    for t in (104,116):
        q=hist[t]['rows']['A']
        q['ids']['R02']['results'][1]=0
        v=q['own']
        v.update(failed=395,delta=1,recover=1,repeat=395)
        for r in (q['against_A100'][-1],v['table'][1]):
            r[1]-=1
            r[0]+=1
    with contextlib.redirect_stdout(io.StringIO()) as output:
        display({a:checked(d,a) for a,d in hist.items()})
    s=output.getvalue()
    assert '1 个初态、1 个原试次' in s and '1、0、0、1|1|' in s
    d=hist[116]
    for k in ('loss','delta','failed','repeat','recover'):
        bad=copy.deepcopy(d)
        bad['rows']['A']['own'][k]+=1
        try:
            checked(bad,116)
        except AssertionError:
            continue
        raise AssertionError(k)
    print('OK, no double counting, five broken identities rejected')


if __name__=='__main__':
    test(Path(sys.argv[1])/'roadCases100.json')
