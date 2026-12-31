"""Verify the stored 96-pool update products and extract only pairwise dot products."""
from hashlib import sha256
from pathlib import Path
import io
import json
import sys

import numpy as np


PIN = '778b7b249d2965f51936a8626dbaf4c783af905bc980dbeb170e16a93627b0fa'
METHODS = ['time', 'balance', 'subset']


def check(d, pairs):
    n = len(d['rows'])
    assert n == 96 and d['part'] == 'formal' and d['methods'] == METHODS
    assert d['offset'] == 622976 and d['size'] == 1749136
    assert d['tag'] == 'Subset97Formala'
    assert [r['index'] for r in d['rows']] == list(range(981000, 981096))
    assert len({r['vector'] for r in d['rows']}) == n
    g = np.asarray(pairs)
    assert g.shape == (3, n, n) and np.isfinite(g).all()
    np.testing.assert_allclose(g, g.transpose(0, 2, 1), rtol=1.e-12, atol=1.e-16)
    assert np.linalg.eigvalsh(g).min() > -1.e-10
    for j, r in enumerate(d['rows']):
        assert r['cards'][0]['rate'] == r['cards'][1]['rate']
        u = r['updates']
        np.testing.assert_allclose(g[:, j, j], np.diag(u['self']), rtol=1.e-10, atol=1.e-14)
        np.testing.assert_allclose(g[:, j, :].sum(1)-g[:, j, j], np.diag(u['other']),
                                   rtol=1.e-10, atol=1.e-13)


def collect(root):
    import torch
    torch.set_num_threads(2)
    raw = Path('subsetGram97formal.json').read_bytes()
    assert sha256(raw).hexdigest() == PIN
    d = json.loads(raw)
    assert d['tag'] == 'Subset97Formala' and d['size'] == 1749136
    pool = root/'target20/search'/d['tag']
    x = torch.empty((3, 96, d['size']), dtype=torch.float64)
    for j, r in enumerate(d['rows']):
        assert r['index'] == 981000+j
        raw = (pool/f'vector-{981000+j}.pt').read_bytes()
        assert sha256(raw).hexdigest() == r['vector']
        v = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['update']
        assert v.shape == (3, d['size']) and v.dtype == torch.float64
        assert torch.isfinite(v).all()
        x[:, j, :].copy_(v)
        np.testing.assert_allclose((v @ v.T).numpy(), r['updates']['self'], atol=1.e-13, rtol=1.e-10)
        del raw, v
    g = (x @ x.transpose(1, 2)).numpy()
    check(d, g)
    return dict(gram=PIN, program=sha256(Path(__file__).read_bytes()).hexdigest(),
                methods=METHODS, pairs=g.tolist())


if __name__ == '__main__':
    print(json.dumps(collect(Path(sys.argv[1])), allow_nan=False, sort_keys=True))
