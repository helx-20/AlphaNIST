"""Descriptive intermediate estimates on the revised simulator only."""
import sys,json
from pathlib import Path
p=json.loads((Path(sys.argv[1])/'cleanWarmStep135.json').read_bytes())
assert [x['b'] for x in p]==['cf92best93h','cw113best114n','cw113best114h']
assert p[1]['receipt']==p[2]['receipt']
assert p[1]['q']['panels'][0]['actor']==p[2]['q']['panels'][0]['actor']==p[1]['receipt']['parent']
assert p[0]['q']['panels'][0]['actor'].startswith('9c29403c1')
assert p[0]['receipt']['parent'].startswith('bf8e59b8')
print('# 修正版仿真器上从两份高分模型再训 1,000 轮，成功率有改善吗？')
print()
print('两条线都从原版训练出的高分检查点出发，在修正版中采集新数据、按策略梯度大小分配使用次数并按次数补权。起点和续训后模型都放到同一修正版中测试。表中差值只描述这 1,000 轮内的变化，同时包含继续训练和抽样方案的影响。')
print()
print('| 轮数 | 动作噪声 | 起点成功率 | 续训成功率 | 挽回 | 新增失败 | 净成功差 | 差值（百分点） | 单项 95% 区间 |')
print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for d in p:
    z=d['q']
    a=z['all']
    assert z['comparable'] and a['n']==102400
    assert d['receipt']['checkpoint']['sha']==z['panels'][1]['actor']
    assert d['receipt']['updates']==1000 and d['receipt']['steps']==262144000
    print('| {} | {} | {:.4f}% | {:.4f}% | {} | {} | {:+d} | {:+.4f} | [{:+.4f}, {:+.4f}] |'.format(
        d['label'],d['scale'],a['old']/1024,a['new']/1024,a['saved'],a['lost'],a['change'][0],a['pp'],*a['ci95_pp']))
print()
print('## 失败原因和设备配对')
print()
print('| 轮数 | 动作噪声 | 续训后超力 | 其他安全失败 | 纯超时 | 超力变化 | 其他安全失败变化 | 超时变化 | 更换设备的库数 |')
print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for d in p:
    z=d['q']
    a=z['all']
    scores=[sum(r) for r in zip(*a['matrix'])]
    assert scores[0]==a['new'] and sum(scores)==a['n'] and sum(a['change'])==0
    print('| {} | {} | {} | {} | {} | {:+d} | {:+d} | {:+d} | {} |'.format(
        d['label'],d['scale'],*scores[1:],*a['change'][1:],sum(z['changed_device'])))
print()
print('每档五库 102,400 局，在修正版中使用同一份替换表，共 37,529 个不同初态。按相同试次配对，区间按初态槽聚类，不含训练种子波动，也没有为三项比较联合校准。部分库使用了不同设备。起点 92,000 轮的测试副本已经把标准差减半，加载时不再额外缩放。续训仍从其未缩放的训练文件恢复。')
print()
print('此表保留修正版已开跑的中间结果。按新的实验安排，后续主线恢复原版全部初态、原版求解器和原始判定。两种环境的成功率分开记。复算输入见 cleanWarmStep135.json。')
