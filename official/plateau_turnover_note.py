"""Post-hoc paired trajectory turnover at the original evaluation noise."""
from hashlib import sha256
import json,sys
from pathlib import Path
import numpy as np


def report(root,family):
    assert family in ('dense','return','packet')
    n=86 if family=='packet' else 88
    file=family+'Turn'+str(n)+'.json'
    d=json.loads((root/file).read_bytes())
    assert d['family']==family and d['trial_count']==102400 and d['slots']==37530
    assert d['ages']==list(range(85,n+1)) and d['draws']==5000
    summary=family+'Full'+str(n)+'.json'
    for f,h in list(d['sources'].items())+[(summary,d['summary'])]:
        assert (root/f).name==f and sha256((root/f).read_bytes()).hexdigest()==h
    c=json.loads((root/summary).read_bytes())
    assert c['inputs']==d['sources'] and c['seed']==d['seed']
    cases=np.array(d['initial'])
    assert cases.shape==(4,5) and (cases.sum(0)==20480).all() and cases[0].sum()==1022
    before=cases.sum(1)
    tests=np.array(d['peer_count'])
    orig=np.array(d['peer_base'])
    assert np.isclose(tests.sum(),102400) and np.isclose(orig.sum(),1022)
    assert tests[2]==8383 and orig[2]==69 and before[3]==8314
    fmt=lambda v:'、'.join(f'{x:,.1f}' for x in v)
    method=dict(P='原始库',M='加一倍',D='加七倍',PR='原始库加重开',MR='加一倍加重开',DR='加七倍加重开',B='平衡分组',R='随机分组')
    print('# 从共同起点看续训后救回和新增的失败')
    print()
    print(f'补充分析，沿用[同轮比较]({summary})的模型、原噪声和五库配对。84 千轮起点成功 101,378 / 102,400 局（99.002%）。'
          f'以下每组按 85 到 {n} 千轮等权平均，单位为每个千轮评测点的局数。'
          '救回指起点评测中失败的那一次测试后来成功，新增指起点成功后来失败。两者之差等于净增成功局数。')
    print()
    print('| 训练数据 | 救回 | 新增 | 净增 | 成功率相对起点（百分点，95% 同时区间） |')
    print('|---|---:|---:|---:|---:|')
    seq=[];by=[];weighted=[];g=[]
    for i,m in enumerate(d['codes']):
        tmp=[]
        assert [r['age'] for r in d['groups'][m]]==d['ages']
        for j,row in enumerate(d['groups'][m]):
            counts=np.array(row['failed_by_initial'])
            s=np.array(row['recovered'])
            y=np.array(row['net'])
            assert np.array_equal(counts[0]+s,cases[0]) and np.array_equal(y,s-counts[1:].sum(0))
            assert np.array_equal(counts.sum(0),20480-np.array(c['counts'][0])[:,i*len(d['ages'])+j])
            p=np.array(row['peer_saved_lost'])
            np.testing.assert_allclose(p.sum(1),[s.sum(),counts[1:].sum()])
            tmp.append([s.sum(),counts[1:].sum(),y.sum(),*y.tolist(),*counts[1:].sum(1),*(p[0]-p[1])])
        v=np.mean(tmp,0)
        x=d['estimates']['items'][m]
        assert np.isclose(x['pp'],v[2]/1024)
        lo,hi=x['joint']
        name=method[m]
        print(f"| {name} | {v[0]:,.1f} | {v[1]:,.1f} | {v[2]:+,.1f} | {x['pp']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
        by.append('| '+name+' | '+' | '.join(f'{k:+.1f}' for k in v[3:8])+' |')
        seq.append('| '+name+' | '+' | '.join(f'{k:.1f}' for k in v[8:11])+' |')
        weighted.append('| '+name+' | '+' | '.join(f'{k:+.1f}' for k in v[11:])+' |')
        g.append(np.isclose(v[11:].sum(),v[2]))
    assert all(g)
    print()
    print(f'每个初态槽的所有抽样、所有轮次和方法一起移动。在五个库和五个任务内按槽配对重抽 5,000 次，'
          f'种子 {d["seed"]}，本页 {len(g)} 项按最大标准化偏差取共同临界值 {d["estimates"]["critical"]:.4f}。'
          '这只量化评测抽样的波动。共同起点只评了一次，重复用于各轮比较，无法由此估计重复训练的变化。')
    print()
    print('## 各任务相对起点的净增成功局数')
    print()
    print('| 训练数据 | 大齿轮 | 16 毫米销 | 12 毫米销 | 8 毫米杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    print(*by,sep='\n')
    print()
    print('## 新增失败来自哪些初态')
    print()
    print(f'只对起点成功的 101,378 个试次，按同库、同任务、同槽在起点的其他抽样划分。'
          f'有过其他失败、其余全成功、没有其他抽样三类各 {before[1]:,}、{before[2]:,}、{before[3]:,} 次。')
    print()
    print('| 训练数据 | 有过其他失败 | 其余全成功 | 单次抽样 |')
    print('|---|---:|---:|---:|')
    print(*seq,sep='\n')
    print()
    print('## 若只随机看同槽的另一次抽样')
    print()
    print('同槽抽得越多，至少一次失败的机会越多。这里给每个试次按同槽其余抽样的失败比例和成功比例分摊净差，'
          '相当于只等概率看另一次。没有其他抽样的单列。三列合计仍是上表的总净增，四舍五入有尾差。'
          f'按该规则三列各含 {fmt(tests)} 个测试试次，其中起点失败 {fmt(orig)} 次。')
    print()
    print('| 训练数据 | 另一次失败 | 另一次成功 | 单次抽样 |')
    print('|---|---:|---:|---:|')
    print(*weighted,sep='\n')
    print()
    print('同一评测初态下，动作采样和后续轨迹会改变。一次试次转好或转坏不能证明该初态已经学会或遗忘。'
          '分任务和分组只作描述。评测槽信息没有进入训练数据、抽样规则或模型选择。'
          f'[逐轮明细]({file})和[复算脚本](plateau_turnover.py)。')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
