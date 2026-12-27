"""Check the entire display on known ledgers, with and without a second stage."""
from pathlib import Path
from contextlib import redirect_stdout
import io
from unittest.mock import patch
import numpy as np
import fork_mix_note as f
from test_fork_mix import exercise


def test():
    x=sum(exercise(i)[0] for i in range(40))
    e=f.decompose(x)
    mass=np.full((2,5),.2)
    for group in (89,93):
        items={k:(mass,x,e) for k in f.IDS[group]}
        for end in (76,80):
            buf=io.StringIO()
            with patch('fork_mix_note.load',return_value=('summary.json',items)),redirect_stdout(buf):
                f.render(Path('.'),group,end)
            s=buf.getvalue()
            times=1 if end==76 else 2
            assert s.count('summary.json')==times
            assert s.count(' | RJ45 | ')==times*8
            assert s.count(f'{e["raw"][0][0]:.3f}%')>=times*4
            assert s.count(f'{sum(e["mix"][0]):+.3f}')>=times*4
            for row in s.splitlines():
                if row.startswith('| '):
                    assert row.count('|') in (8,9,16)
    print('PASS all four layouts, task rows, source labels and effect columns')


if __name__=='__main__':
    test()
