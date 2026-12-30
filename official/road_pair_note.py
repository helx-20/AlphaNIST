"""Render the 92k->100k comparison. The primary 116k decision stays separate."""
import json,sys
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np

LABELS={'MR':'加一倍，提前八步','CR':'加一倍，超力加权，提前八步','DR':'加七倍，提前八步','F':'加七倍，提前四步','A':'加七倍，动态调整'}


def cell(d,k):
    x=d['items'][k]
    a=round(x['pp']*1024)
    assert abs(x['pp']*1024-a)<1.e-6
    if x['joint'] is None:
        return f'{a:+d}（区间不可估）'
    lo,hi=(i*1024 for i in x['joint'])
    return f'{a:+d} [{lo:+.1f}, {hi:+.1f}]'


def render(root):
    name='roadPair117.json'
    d=json.loads((root/name).read_bytes())
    assert d['family']==25 and d['trials']==102400 and d['slots']==37530
    assert d['scale']==.6 and d['ages']==[92000,100000] and d['draws']==5000 and d['seed']==1179210
    assert list(LABELS)==d['codes'] and len(d['files'])==3
    for k,h in d['files'].items():
        assert sha256((root/k).read_bytes()).hexdigest()==h
    print('# 六成推理噪声下，再训八千轮后发生了什么？\n')
    print('只比较同一张卡上有两次完整评测的五个重开组。每个模型把自身动作标准差乘 0.6。两点各测相同的 102,400 个试次，保留相同初态的重复次数和道号。'
          '这里的“挽回”指同一试次从失败变成成功，“新增”指从成功变成失败。\n')
    print('| 开局与重开方式 | 9.2 万轮成功率 | 10 万轮成功率 | 两次都败 | 挽回 | 新增 | 净增成功 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,label in LABELS.items():
        r=d['data'][m]
        v=np.asarray(r['transitions'])
        assert np.asarray(r['by_task']).shape==(5,6,6) and np.array_equal(np.sum(r['by_task'],axis=0),v)
        assert v.sum()==102400 and v[1:,1:].sum()==r['both']
        assert v[1:,0].sum()==r['saved'] and v[0,1:].sum()==r['lost']
        assert v[1:].sum()==r['first'] and v[:,1:].sum()==r['last']
        assert r['net']==r['first']-r['last']==round(d['items'][m+'_success']['pp']*1024)
        print(f"| {m} {label} | {v[0].sum()/1024:.4f}% | {v[:,0].sum()/1024:.4f}% | {r['both']} | {r['saved']} | {r['lost']} | {r['net']:+d} |")
    print('\n## 每 102,400 局的变化\n')
    print('取十万轮减 9.2 万轮。成功增加为好，超力和纯超时减少为好。方括号内是 25 项共用的 95% 同时区间。超力优先归类，其他安全失败单列点估计，因此四项净变化相加为零。\n')
    print('| 组 | 成功 | 超力 | 纯超时 | 其他安全失败 |')
    print('|---|---:|---:|---:|---:|')
    for m in LABELS:
        v=np.asarray(d['data'][m]['transitions'])
        delta=v.sum(0)-v.sum(1)
        for k,b in [('success',delta[0]),('force',delta[1:4].sum()),('timeout',delta[5])]:
            assert b==round(d['items'][m+'_'+k]['pp']*1024)
        print('| '+m+' | '+' | '.join(cell(d,m+'_'+k) for k in ['success','force','timeout'])+f' | {delta[4]:+d} |')
    print('\n## 两组的成功数差距有没有拉开？\n')
    print('以 A−DR 为例，先在同一试次上算各自前后变化，再算两者的差。正数表示动态组相对提前八步组改善。\n')
    print('| 组别 | 9.2 万轮差 | 10 万轮差 | 成功数差距变化及同时区间 |')
    print('|---|---:|---:|---:|')
    for u,v in combinations(LABELS,2):
        a,b=d['data'][u],d['data'][v]
        k=v+'_'+u
        before=a['first']-b['first']
        after=a['last']-b['last']
        assert after-before==round(d['items'][k]['pp']*1024)
        print(f'| {v}−{u} | {before:+d} | {after:+d} | {cell(d,k)} |')
    print('\n## 这些数能说明什么\n')
    r=d['data']['A']
    print(f"动态组曾经失败的 {r['first']} 局里，{r['saved']} 局转为成功，同期另有 {r['lost']} 局出现新失败。两点相差 {r['net']:+d} 局。"
          '两次端点评测只能比较这两个模型，无法确定中间的变化轨迹。原噪声下的四点均值单独报告。\n')
    print('按库和任务分成 25 层，同一层内按初态整组重抽，所有方法和两个检查点共用抽样。每次按抽中试次重新计算层内比例，再等权合并。'
          f"共 37,530 个初态，5,000 次重抽，临界倍数 {d['critical']:.5f}。"
          '先看过部分结果才做此比较。区间只体现评测初态的差异，未包括训练种子差异和看过旧点后选组的影响。\n')
    print('[9.2 万轮](PEAK_SCALE_RESULT_CN.md) · [十万轮](SEVEN_SCALE_RESULT_CN.md) · [逐任务转移与区间](roadPair117.json) · [11.6 万轮事先方案](ROAD_PLAN_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
