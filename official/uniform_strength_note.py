"""Read-only rendering and independent checks of the mixture-strength grid."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from uniform_budget import CONTROL,NAMES
from uniform_strength import LEVELS,FIELDS,anchor,measure


def verify(folder):
    b=(folder/'uniformBudget63.json').read_bytes()
    orig=json.loads(b)
    assert orig['source']==sha256((folder/'uniformTransfer63.json').read_bytes()).hexdigest()
    d=json.loads((folder/'uniformStrength63.json').read_bytes())
    assert d['budget']==orig['budget']==5000 and d['source']==sha256(b).hexdigest()
    assert d['fractions']==[i/8 for i in LEVELS] and d['fields']==FIELDS
    assert d['types']==['failure','safety','timeout']
    r=d['windows']
    assert list(r)==list(orig['windows'])==['55','56','57','58','59']
    for age,win in r.items():
        ref=orig['windows'][age]
        assert list(win)==list(NAMES)[1:-1]
        budget=sum(x['steps'] for x in ref['blocks'])
        for m,data in win.items():
            assert len(data)==len(LEVELS)
            anchor(data[0],ref['methods'][CONTROL]['equal_steps'])
            anchor(data[4],ref['methods'][m]['equal_steps'])
            assert all(data[0]==v[0] for v in win.values())
            for row in data:
                assert row==measure(np.asarray(row['totals']),row['max_ratio'])
                assert abs(row['totals'][3]-budget)<1.e-5
                assert row['ess_per_10k'][0]<=row['per_10k'][0]+1.e-9
            assert data[4]['survivor_bound']<2.8
    return r


def combine(panel,ages):
    assert len(ages)>0 and len(set(ages))==len(ages)
    result={}
    for m in panel['59']:
        result[m]=[]
        for i in LEVELS:
            rows=[panel[a][m][i] for a in ages]
            x=np.sum([v['totals'] for v in rows],axis=0)
            r=measure(x,max(v['max_ratio'] for v in rows))
            if len(rows)==1:
                assert r==rows[0]
            result[m].append(r)
    return result


def render(folder):
    panel=verify(folder)
    labels=dict(NAMES,pooltree='固定风险（两组相同）')
    print('# 风险抽样占比怎样影响每万步遇到的失败\n')
    print('把开局分布中按风险抽取的部分从 0% 调到 75%，其余按全库 262,144 个槽均匀抽取。'
          '50% 是原训练用量。所有数字都从[均匀组的未来开局](UNIFORM_TRANSFER_CN.md)重算，'
          '保持当时的策略、结局、局长及已有的风险表不变，没有额外训练。\n')
    print('固定风险表的每万步有效失败数在 12.5% 这档最高。逐槽历史不分裂组在开熵阶段以 37.5% 略高，'
          '关熵阶段以 62.5% 略高。把两段合在一起，37.5% 和 50% 相差不到 0.001。'
          '这些是固定数据下权重集中程度的比较，无法据此判定 PPO 最终成功率。')
    phases=[('开熵的前 4,000 轮',['55','56','57','58']),('关熵的后 1,000 轮',['59']),('合并 5,000 轮',list(panel))]
    for name,ages in phases:
        data=combine(panel,ages)
        print(f'\n## {name}的每万步有效失败数\n')
        print('| 抽样表来源 | '+' | '.join(f'{12.5*i:g}%' for i in LEVELS)+' |')
        print('|---|'+'---:|'*len(LEVELS))
        for m,rows in data.items():
            print('| '+labels[m]+' | '+' | '.join(f"{x['ess_per_10k'][0]:.4f}" for x in rows)+' |')
    full=combine(panel,list(panel))
    assert abs(full['histplain'][3]['ess_per_10k'][0]-full['histplain'][4]['ess_per_10k'][0])<.001
    for j,(_,ages) in enumerate(phases):
        v=combine(panel,ages)
        best=lambda k:int(np.argmax([z['ess_per_10k'][0] for z in v[k]]))
        assert best('pooltree')==1 and best('histplain')==[3,5,3][j]
    print('\n## 关熵段的失败类型和权重\n')
    print('每列失败数都按一万仿真步折算。有效失败数先合并一类失败的权重再计算，'
          '两类有效数的和一般不等于合并值。最后两列取整个 5,000 轮各表、各槽的最大比值和它乘以 4/3 的上界，'
          '后者是假设该槽有低分抽签幸存路径。原运行要求逐路径权重严格小于 2.8。'
          '62.5% 和 75% 只作离线测算，不更改运行时检查。')
    for m,rows in panel['59'].items():
        print('\n### '+labels[m]+'\n')
        print('| 风险占比 | 失败 | 安全 | 超时 | 有效失败 | 有效安全 | 有效超时 | 步权重有效比例 | 最大 p/q | 乘 4/3 |')
        print('|---:|'+'---:|'*9)
        for i,(row,peak) in enumerate(zip(rows,full[m],strict=True)):
            values=(*row['per_10k'],*row['ess_per_10k'])
            print(f'| {12.5*i:g}% | '+' | '.join(f'{x:.3f}' for x in values)
                  +f" | {row['step_ess']:.2%} | {peak['max_ratio']:.3f} | {peak['survivor_bound']:.3f} |")
    print('\n## 怎样复算\n')
    print(r'设 $u=1/N$，存档表为 $q_{50}$，风险占比为 $a$。各槽采用 $q_a=u+2a(q_{50}-u)$。'
          r'正占比时各槽理论排序不变。每次任一表更新就另开一段，逐段沿用[按仿真步对齐的权重](UNIFORM_BUDGET_CN.md)。'
          r'把各段一阶矩相加后平方，再除以各段二阶矩之和，最后除以总步数并乘一万。'
          '开局取出生时可用的概率表，同一时刻先开局再换表。每个千轮窗口单独留足 350 步，窗口合并时仍使用这些完整开局。')
    print('\n0% 复算均匀组，50% 复算各自原表。两个端点逐段核对抽取数、两种失败数、局长和权重矩。'
          '历史版使用原历史，调整真实训练强度后，后续历史和策略也会改变。来自分裂组的表只表示其初态概率，'
          '没有模拟分支。统计量描述权重集中程度，未扣除局间相关性。\n')
    print('[五个窗口的原数](uniformStrength63.json) · [逐局和分段计算](uniform_strength.py) · '
          '[独立逐局测试](test_uniform_strength.py) · [校验和制表](uniform_strength_note.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
