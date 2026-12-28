"""Replay the D-specific frozen test from committed source and reuse the original decomposition."""
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import make_balance_dense as derive
import balance_note as original

EXPECTED='bafccb5d679665310d721387131671a5857c7863efa27fce504119ac2d4e3d38'
LOOKUP='0a27bc6136f3f12bb8d210e9a23fe91888249f16773c45c5966469c6597695d8'


def code(folder):
    assert derive.build(folder,'make')==EXPECTED
    assert derive.build(folder,'check')==EXPECTED
    spec=importlib.util.spec_from_file_location('joint_locked_stats',folder/'balance_stats.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.SEED==980096 and mod.CODES==original.CODES
    return mod


def read(root):
    file=root/'jointGram97formal.json'
    data=json.loads(file.read_bytes())
    pilot=json.loads((root/'jointGram97pilot.json').read_bytes())
    r=json.loads((root/'jointResults97.json').read_bytes())
    assert data['table']==pilot['table']==LOOKUP and data['part']=='formal'
    assert pilot['part']=='pilot' and len(pilot['rows'])==2
    assert data['actor']==pilot['actor']==r['actor'] and data['network']==pilot['network']
    assert data['methods']==pilot['methods']==['time','shuffle','balance']
    assert max(c['max_relative'] for x in pilot['rows'] for c in x['cards'])<.01
    assert min(c['min_cosine'] for x in pilot['rows'] for c in x['cards'])>.999
    with TemporaryDirectory() as tmp:
        stats=code(Path(tmp)/'locked')
        assert stats.run(file)==r and r['source']==sha256(file.read_bytes()).hexdigest()
    return r,data


def note(r,data):
    stream=StringIO()
    with redirect_stdout(stream):
        original.render(r,data)
    report=stream.getvalue()
    for src,dst in (
        ('# 在四倍候选数据中平衡训练批','# 加份训练库内的四倍候选池分组'),
        ('本次冻结 84,000 轮策略。','本次冻结 84,000 轮策略，三个对照均用 D 训练库。每个任务给历史上成败均出现过的开局增加总计七倍于该任务原始开局数的份额。'),
        ('C 按原时间顺序','本表内 D 是共同的初态分布。不能用这里的降幅推算相对原库的总变化，也不能推断对原库无偏。\n\nC 按原时间顺序'),
        ('BALANCE_POOL_CN.md','BALANCE_DENSE_CN.md'),
        ('balanceGram97pilot.json','jointGram97pilot.json'),
        ('balanceGram97formal.json','jointGram97formal.json'),
        ('balanceResults97.json','jointResults97.json')):
        assert report.count(src)==1
        report=report.replace(src,dst)
    print(report,end='')


if __name__=='__main__':
    if sys.argv[1]=='test':
        with TemporaryDirectory() as tmp:
            code(Path(tmp)/'locked')
        data=original.get(Path(sys.argv[2]))
        with redirect_stdout(StringIO()):
            note(*data)
        print('D code and report structure passed')
    else:
        note(*read(Path(sys.argv[1])))
