"""Describe post-limit action displacement. This diagnostic contains no new rollout."""
import sys,json
from pathlib import Path
import numpy as np
D=Path(sys.argv[1])
x=json.loads((D/'nativeDecomp140a114.json').read_bytes())
assert x['age']==114 and x['axes']==['actor','normalizer','spread']
names={'bn':'常规','gsn':'单池按梯度分配','gdna':'双池均分','gdpa':'双池按梯度分配'}
tasks=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
assert set(names)==set(x['rows'])
for v in names:
    rec=json.loads((D/('source140'+v+'114.json')).read_bytes())
    assert rec['checkpoint']['sha']==x['rows'][v]['source']
    assert rec['checkpoint']['iteration']==114000
def row(*args):print('| '+' | '.join(str(v) for v in args)+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
def pct(v):return f'{v:.2%}'
def cell(v,scale='0.5',sub='uniform',joints=slice(0,7)):
    r=x['rows'][v]['cells'][scale][sub]
    a,b=np.array(r['raw'])[:,joints],np.array(r['applied'])[:,joints]
    c=np.array(r['parts'])[:,joints]
    assert a.shape==b.shape==(8,c.shape[1]) and c.shape[0]==3
    assert np.allclose(b[7],c.sum(0))
    assert np.all(a>=b) and b[7].sum()>0
    return dict(n=r['n'],rms=np.sqrt(b[7].mean()),before=np.sqrt(a[7].mean()),
                parts=c.sum(1)/b[7].sum(),single=np.sqrt(b[[1,2,4]].mean(1)),
                last=np.sqrt(np.maximum(0,b[7])).tolist(),retain=b[7].sum()/a[7].sum())
def table(scale):
    head('续训方式','限幅前距离','限幅后距离','均值网络','输入归一化','动作标准差')
    for v,title in names.items():
        a=cell(v,scale)
        assert a['n']==9600
        row(title,f"{a['before']:.5f}",f"{a['rms']:.5f}",*map(pct,a['parts']))
def span(vals):
    s=list(vals)
    return pct(min(s))+' 至 '+pct(max(s))

print('# 续训最初 1,000 轮，哪些变化影响了实际动作指令？\n')
print('在原版仿真器的四组续训中，固定输入并把测试噪声减半，前七维限幅后的动作差平方里，均值网络的贡献占 '+span(cell(v)['parts'][0] for v in names)+'，输入归一化的贡献占 '+span(cell(v)['parts'][1] for v in names)+'。这里比较同一输入下的动作变化，只能定位变化来自哪里。对成功率的影响必须拿完整仿真核对。\n')
print('原模型取 113,000 轮，四组新模型取 114,000 轮。每个输入给两个模型相同的标准高斯随机数，计算两者下发动作之差的平方，对随机数、观测和七个关节平均，再开方得到表中距离。动作单位沿用策略输出，未按各关节起点噪声大小缩放。\n')
print('## 测试噪声减半')
table('0.5')
print('\n## 原噪声')
table('1.0')
print('\n对每份旧模型依次替换均值网络、输入归一化、动作标准差。每换一项就记录距离平方的增量，六种顺序各算一次再平均，最后除以全部替换的距离平方。三项比例和为 100%，若一项抵消了别的变化，比例可以是负数。\n')
print('## 每次只换一项会怎样\n')
print('从相同的旧模型出发，直接量限幅后距离，噪声减半。三项单独替换距离各自开方，不相加。')
head('续训方式','只换均值网络','只换输入归一化','只换标准差','三项全换','仅第八维的总距离')
for v,title in names.items():
    d=cell(v)
    row(title,*[f'{i:.5f}' for i in (*d['single'],d['rms'],cell(v,joints=slice(7,8))['rms'])])
print('\n## 五项任务和历史安全失败前的观测\n')
print('表中为均值网络对前七维动作差平方的贡献比例，测试噪声减半。前五列来自同一组 9,600 条均匀观测，每项 1,920 条。后两列分别看历史引导采集的 9,600 条观测及安全失败前 5 步的 901 条观测。')
head('续训方式',*tasks,'引导采集','安全失败前')
for v,title in names.items():
    cells=[cell(v,sub=s) for s in [*['task'+str(i) for i in range(5)],'guided','before_safety']]
    assert [a['n'] for a in cells]==5*[1920]+[9600,901]
    row(title,*[pct(z['parts'][0]) for z in cells])
print('\n## 减半噪声时的七个关节\n')
print('下表是各关节的限幅后距离。第八维直接传递，单列在上面的单项替换表里。')
head('续训方式',*[f'第 {k} 维' for k in range(1,8)])
for v,title in names.items():row(title,*[f'{i:.4f}' for i in cell(v)['last']])
print('\n按 0.9 系数的同一限幅函数逐维积分，均值和标准差采用网络实际输出。均值网络包括感知编码器，输入归一化只换观测统计量。观测取自先前独立的训练记录，四组使用同一份。旧策略遇到的安全失败不代表当前模型也会失败。这些数不衡量梯度大小、关节扭矩、接触力或真实轨迹上的成功率。')
print('\n原表为 nativeDecomp140a114.json。复算使用 native_decomp.py、hundred_distance.py 和 native_decomp_note.py。test_native_decomp.py 用 448 次独立数值积分和闭式分解核验。')
