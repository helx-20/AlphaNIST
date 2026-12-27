"""Render a synthetic full crossover after checking all four noise identities."""
from contextlib import redirect_stdout
from io import StringIO
import json,tempfile
from pathlib import Path
import numpy as np
from aim_noise_note import render
from aim_noise_stats import ORDER,estimate

if __name__=='__main__':
    rng=np.random.default_rng(127)
    y=rng.integers(0,3,(5,5,4096,40),dtype=np.int8)
    slots=np.broadcast_to(np.arange(4096)%32,y.shape[:3])
    a=estimate(y,slots)
    names=[str(k) for k in range(40)]
    x=dict(files={},analysis=a,order=names,cell_order=ORDER,native_scales={k:[.5]*8 for k in names})
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        (root/'aimNoiseFull93.json').write_text(json.dumps(x))
        txt=StringIO()
        with redirect_stdout(txt):
            render(root)
        assert len(txt.getvalue().splitlines())>=50
        from aim_noise_chart import draw
        image=root/'test.png'
        draw(image,x)
        assert image.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    print('OK crossover rendering')
