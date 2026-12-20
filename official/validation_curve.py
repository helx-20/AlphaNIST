"""Audit uniform quick validation of the 42000 onward continuation."""
import hashlib
import json
import sys
from pathlib import Path
from five_report import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curve(root, checkpoints):
    bank = sha(root / 'bank.pt')
    records = []
    assert len(checkpoints) >= 4
    for i, model in enumerate(checkpoints):
        k = 42000 + 1000*i
        assert model.name == f'model_{k}.pt'
        digest = sha(model)
        data = json.loads((root / f'valid-{k}.json').read_text())
        assert data['bank']==bank and data['horizon_steps']==375 and data['quick_per_task']==4096
        rows = data['trials']
        assert len(rows) == 8
        for j,r in enumerate(rows):
            assert r['sha']==digest and r['factor']==.9 and r['seed']==8741+j
            assert r['model']==model.name and r['excluded']==0
            assert r['lane']==list(range(2560)) and len(r['slots'])==2560
        pairing = [[r[field] for field in ('initial','lane','task','tag','slots')] for r in rows]
        if not records:
            reference = pairing
        assert pairing==reference
        stats = summarize(data)
        assert stats==json.loads((root / f'valid-{k}-summary.json').read_text())
        records.append(dict(iteration=k,steps=42001*131072+(k-42000)*262144,model_sha=digest,**stats))
    return dict(bank_sha=bank,seeds=list(range(8741,8749)),cap=.9,horizon_steps=375,records=records)


if __name__=='__main__':
    print(json.dumps(curve(Path(sys.argv[1]),list(map(Path,sys.argv[2:]))),indent=2,allow_nan=False))
