"""Bind the equal-budget control to its own verified 64k prefix only."""
from pathlib import Path
import json
import re

NAME='flatplain'
SOURCE='SearchFlatplainS68U7000'
CODE='cc8ef9b1c1864d24b62cc0d88bd07f7f26bdcb07'
TABLE='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'
RATIO='b628624eed2bdb37f3b2046ae9031d0f23df329329e0103e4e9b1d17f7f54755'
SEEDS=(70,71)
PILOT=36
UPDATES=5000
AGES=tuple(range(65000,69001,1000))


def check(record):
    assert record['stem']==SOURCE and record['code']==CODE
    assert record['age']==64000 and record['entropy_on']==6000 and record['entropy_off']==0
    assert record['table']==TABLE and record['ratio']==RATIO and not record['solver_faults']
    assert record['observations']==11272323072 and record['optimizer_steps']==1280020
    for k in ('sha','prefix','release','pilot'):
        assert re.fullmatch('[0-9a-f]{64}',record[k])
    assert record['lr']>=9.9999997e-6 and record['lr']<=.010001
    return record['sha'],record['lr']


RECEIPT=json.loads(Path(__file__).with_name('uniformParent69.json').read_bytes())
START,LR=check(RECEIPT)
PARENTS={NAME:dict(actor=START,lr=LR)}
