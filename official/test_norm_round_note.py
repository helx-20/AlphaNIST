import tempfile
from pathlib import Path
from test_norm_round_stats import mock
from norm_round_stats import summarize
from norm_round_note import show
import json,io,contextlib
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'mock.json'
    doc,y=mock()
    p.write_text(json.dumps(doc))
    z=json.loads(json.dumps(summarize(p),allow_nan=False))
    assert z['active']==36 and z['n']==48
    out=io.StringIO()
    with contextlib.redirect_stdout(out):show(z)
    words=out.getvalue()
    assert words.count('均匀有放回')>=9 and '36 项同时' in words
    print('ROUND_MOCK_OK',len(words),z['steps'])
