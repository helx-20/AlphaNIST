"""Rebuild the coordinatewise paired diagnostic from the compact extract."""
import json,sys
from pathlib import Path
import numpy as np
from signed_scale import digest,stats,schema


def read(root,stage):
    file,tag,start,arms,pairs=schema(stage)
    y=(root/file).read_bytes()
    d=json.loads((root/('signed'+stage.title()+'118.json')).read_bytes())
    gram=json.loads(y)
    assert digest(y)==d['source'] and digest((root/'signed_scale.py').read_bytes())==d['program']
    assert d['stage']==stage and d['init']['model']==gram['actor'] and d['init']['offset']==gram['offset']==622976
    assert d['peak']<1.e-9 and gram['methods']==d['methods']
    for a,b in zip(d['rows'],gram['rows'],strict=True):
        assert (a['index'],a['hash'])==(b['index'],b['vector'])
        x=np.array(a['coords'])
        assert np.all(np.diagonal(np.array(b['self']),axis1=-2,axis2=-1)>np.sum(x*x,axis=-1))
    z=stats(d)
    v=d['results']
    for k in ('family','draws','seed','columns'):
        assert z[k]==v[k]
    np.testing.assert_allclose(z['critical'],v['critical'],atol=1.e-10,rtol=1.e-10)
    for k,t in z['effects'].items():
        for label,val in t.items():
            np.testing.assert_allclose(val,v['effects'][k][label],rtol=1.e-10,atol=1.e-10)
    return d


def show(row,f):
    m,s,l,u,n=row
    return f'{m*f:+.2f} [{l*f:+.2f}, {u*f:+.2f}]'


def report(root,stage):
    d=read(root,stage)
    piece=stage=='piece'
    z=d['results']
    t=z['effects']
    sigma=d['init']['std'][3]
    assert abs(sigma-.26944)<1.e-6
    k='W-R'
    if piece:
        print('# 缩短入选片段后，噪声参数从梯度到实际更新的变化')
        print()
        print('另取 96 个新数据池，沿用前一轮诊断定义。随机组 R 每段 32 步，优先组选取的单位 W、E、S 分别为 32 步、8 步、1 步。三组都在原 32 步回报算完后取样。')
    else:
        assert t['W']['sweep'][3][2]>0 and t['W']['first'][3][2]>0 and t['W']['update'][3][3]<0
        assert t[k]['update'][3][3]<0 and t[k]['sweep'][3][2]>0 and t[k]['first'][3][2]>0
        print('# 第四关节在起点倾向增大噪声，完整更新后却缩小')
        print()
        print('实训中，按优势挑片段的两次训练在第一个千轮都出现第四关节噪声大幅收缩。回看 84 千轮的 96 个数据池，单看起点梯度会把方向看反。选片段组整段负梯度有 94 池为正，但走完 20 步 Adam 后有 86 池标准差变小。')
        assert t['W']['sweep'][3][4]==2 and t['W']['update'][3][4]==86
        print()
        print('P 随机取一个完整时间块，R 在四倍数据中均匀抽取 32 步片段，W 让带权优势波动大的片段更容易入选。C 在优化选取概率时，还约束入选优势的一阶、二阶矩在抽签期望下与全池一致。W、C 均校正入选权重。')
    print()
    print('## 第四关节的噪声标准差')
    print()
    print(f'共同起点为 {sigma:.6f}。前两列是起点损失的负梯度，正号表示沿此方向走一小步，标准差会增大。第三列是实际更新后的标准差减去起点值。每格给均值及 95% 同时区间。它们单位不同，只比较方向。')
    print()
    print('| 组或组差 | 整段负梯度 ×10⁴ | 首小批负梯度 ×10⁴ | 二十步位移 ×10⁶ | 位移为负的池数 |')
    print('|---|---:|---:|---:|---:|')
    for m in (*d['methods'],*schema(stage)[4]):
        r=t[m]
        print('| '+m.replace('-','−')+' | '+' | '.join([show(r[l][3],f) for l,f in zip(d['channels'],(1e4,1e4,1e6))])+f" | {int(r['update'][3][4])}/96 |")
    print()
    print(f"起点的熵项本身向增大标准差的方向贡献 0.006 / {sigma:.6f}，约为 {0.006/sigma:.5f}。这是按整段权重均值为一计算的。整段负梯度扣除该项，W 的策略项约为 {t['W']['sweep'][3][0]-.006/sigma:+.5f}，R 约为 {t['R']['sweep'][3][0]-.006/sigma:+.5f}。")
    print()
    print('## 相对随机选取，八个维度分别怎样变化')
    print()
    print('| 比较 | 动作维度 | 整段负梯度差 ×10⁴ | 首小批负梯度差 ×10⁴ | 二十步位移差 ×10⁶ |')
    print('|---|---:|---:|---:|---:|')
    for m in (('W-R','E-R','S-R') if piece else ('W-R',)):
        r=t[m]
        for j in range(8):
            print(f"| {m.replace('-','−')} | {j+1} | "+' | '.join([show(r[l][j],f) for l,f in zip(d['channels'],(1e4,1e4,1e6))])+' |')
    print()
    print('## 这项检查能回答什么')
    print()
    print('每个池都从同一份策略与优化器状态出发。先比较同一参数下的整段和随机首小批，再比较四个小批重复五遍之后的实际位移，位移取两次独立打乱的平均。保存的首小批梯度使用独立排列，不对应这两条更新轨迹的第一步。')
    print()
    print('二十步中参数、概率比、截断、梯度限幅、学习率和 Adam 的状态都会变化。起点负梯度不能代替整轮位移。这里无法认定哪一步导致反向，也不能把单轮位移乘以一千预测长训，更不能据此归因成功率。')
    print()
    print(f"从每个池的完整向量按原模型参数顺序取 8 个标准差参数。逐池核文件摘要并重建 3 组各 4×4 的全部内积。以池为独立单位，对 {z['family']} 个均值同步施加 10,000 组高斯乘子，取标准化绝对偏差最大值的第 95 百分位，临界值 {z['critical']:.5f}，种子 {z['seed']}。负号计数只作描述。")
    print()
    print('这是观察实训后做的诊断。区间只描述固定起点下换池的波动，不包括训练种子的差异。完整的逐池坐标、各组及组差结果随报告保留，不调整原成功率或方差判据。')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'pick')
