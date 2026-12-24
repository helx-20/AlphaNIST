"""Explain the first-step comparison separately from any later full-batch study."""
import json,sys
from pathlib import Path
from hashlib import sha256

LABEL=dict(random='随机',head='学习打分',weighted='加权失败方差',duration='时长校正')
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def num(z):
    return f"{z['weighted']:.3f}（{z['count']:,}）" if 'weighted' in z else '—'


def render(root,device):
    assert device in ('cpu','cuda')
    f='siblingGradient76'+device+'.json'
    r=json.loads((root/f).read_bytes())
    path=root/'siblingResidual76.json'
    d=json.loads(path.read_bytes())
    assert sha256(path.read_bytes()).hexdigest()==r['residual']
    assert r['device']==device and r['archive']==d['frozen']==sha256((root/'head76formal.json').read_bytes()).hexdigest()
    assert r['per_age']==16 and r['workers']==128 and r['joint']==8
    print('# 分裂后的第一步，两路能否互相做对照\n')
    print('在 72,000 轮冻结策略的[独立选源数据](FORK_HEAD_RESULT_CN.md)上，保留每个时点的 16 个双卡批次和原四份名单。每份名单共 3,072 对。在同一状态出发的两条路径上，第一步未标准化优势分别为 A 和 B。只比较首步策略网络梯度的方差，后续动作、价值目标和共享前缀均不改动。没有使用五库测试结果。')
    if device=='cpu':
        print(f"\n**CPU 复算，待原卡复核。** 使用采样时存下的动作、均值和标准差计算高斯对数概率的导数。在 CPU 上重建均值网络对参数的导数。CPU 重放均值与原卡的最大绝对差为 {r['max_abs']:.5f}，逐维除以动作标准差后的最大差为 {r['max_scaled']:.5f}。后者不能当作梯度误差的上界。")
    else:
        assert r['width']==4096 and r['cards']==[0,1,6,7]
        print(f"\n在原采集卡上按原矩阵乘精度复算，输入补齐到每批 4,096 道。选中来源和副本放回各自道号，其余道不贡献梯度。逐维均值与采集记录的最大绝对差为 {r['max_abs']:.7g}。高斯密度导数在采集时的均值、标准差和动作上计算。")
        old=json.loads((root/'siblingGradient76cpu.json').read_bytes())
        assert all(old[k]==r[k] for k in ('archive','residual','model','workers','dimensions'))
        dif=max(abs(row[z]['change']-old['arms'][k][z]['change']) for k,row in r['arms'].items() for z in ('half','one'))
        print(f"\n以两路分开反传得到的 G 和 H 为准。八个方差变化估计相对[原 CPU 结果](siblingGradient76cpu.json)最多偏移 {dif*100:.4f} 个百分点。")
    print('\n## 实际首步梯度与优势平方和的变化\n')
    print('将 A、B 分别换为 A−βB、B−βA。下表均相对 β=0，负值表示减小。优势平方和按开局权重平方加权，梯度一列保留批内所有对之间的交叉项。区间同时覆盖四种选源和两个非零系数。')
    print('\n| 选源 | β | 优势平方和变化 | 首步梯度方差变化 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|')
    for k,label in LABEL.items():
        q=r['arms'][k]
        assert q['raw_ratio']==d['arms'][k]['all']['weighted']
        for j,name in enumerate(('half','one')):
            y=q[name]
            lo,hi=y['joint']
            print(f"| {label} | {(j+1)/2:g} | {q['squared_advantage_change'][j]:+.1%} | {y['change']:+.1%} | [{lo:+.1%}, {hi:+.1%}] |")
    print(r"""
设 $S_1,S_2$ 是各自动作的对数概率对策略网络参数的梯度。对同一个双卡批次的全部选中来源求和，

$$G=\sum\frac w2(S_1 A+S_2 B),\qquad H=\sum\frac w2(S_1 B+S_2 A).$$

对 $G-\beta H$，方差迹的改变量为 $\beta^2 V(H)-2\beta C(G,H)$。其中 $C$ 是交叉协方差的迹。先在每个时点内用 16 批算样本方差和协方差，再对四个时点等权平均，最后除以 $V(G)$。每次按双卡整批配对重抽，所有规则共用批次索引。共重抽 10,000 次，按各项标准误缩放后取最大绝对偏差的 95% 分位数。
""")
    print('| 选源 | V(G) | V(H) | C(G,H) |')
    print('|---|---:|---:|---:|')
    for k,label in LABEL.items():
        y=r['arms'][k]
        print(f"| {label} | {y['g']:,.1f} | {y['h']:,.1f} | {y['cross']:,.1f} |")
    print(r"""
## 为什么优势平方和不能替代梯度

记 $\rho=\sum w^2 AB/\sum w^2 (A^2+B^2)/2$，这是未中心化二阶矩的比值。两路互减后的优势平方和相对变化恰好等于 $\beta^2-2\beta\rho$。梯度还包含得分向量本身和交叉项。例如同一状态下两路独立同分布时，$\mathbb{E}\|S_1 B+S_2 A\|^2$ 中包含 $2\|\mathbb{E}[SA]\|^2$，仅用优势平方和会遗漏。

下两表为各子集的 $\rho$，括号内是成对来源数。样本少或极端失败占比高的格子波动可能很大。""")
    for title,field in [(TASKS,'task'),(('低于 1%','1%–3%','3%–10%','10%–30%','至少 30%'),'band')]:
        print('\n| 选源 | '+' | '.join(title)+' |')
        print('|---|'+'---:|'*5)
        for k,label in LABEL.items():
            print('| '+label+' | '+' | '.join(num(z) for z in d['arms'][k][field])+' |')
    print('\n分档按复制前的失败概率预测，左闭右开，最后一档含上端点。风险档在各选源规则中所占比例不同。')
    print('\n在冻结策略且两路独立时，另一条路径提供与本路动作无关的基线。实际 PPO 还会标准化优势、裁剪概率比并重复更新。这项诊断没有包含共享前缀、后续动作、其余开局与首步之间的协方差，不能按首步数量比例推算整批收益，也不能据此判断最终成功率。')
    if device=='cuda':
        print('\n## 两种反向传播次序的影响\n')
        print('把两路系数先加到源道再反传，与在原道号分别反传比较。每个误差先按单卡、单批、选源规则计算梯度差的二范数，再除以分开反传时的梯度范数。下表列各自最大值。最后两列检验半减是否受浮点运算次序影响，分别给出直接对互减后的优势反传与用 G−0.5H 重组的相对误差，以及两种半减方差变化估计之差。')
        print('\n| 选源 | 合并道号 G | 合并道号 H | 合并道号半减 | 原道号直接半减与线性重组 | 方差变化之差（百分点） |')
        print('|---|---:|---:|---:|---:|---:|')
        for k,label in LABEL.items():
            z=r['arms'][k]
            err=' | '.join(f'{v:.4%}' for v in z['max_relative'])
            print(f"| {label} | {err} | {100*z['check']['gap']:+.5f} |")
        print('\n[原道号重放](sibling_device.py) · [独立小网络对照](test_sibling_device.py)')
    print('\n[优势汇总](siblingResidual76.json) · [梯度结果]('+f+') · [首步梯度重建](sibling_gradient.py) · [协方差和区间](sibling_analysis.py) · [验证](test_sibling_gradient.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
