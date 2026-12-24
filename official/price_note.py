"""Render the frozen candidate audit, with no imputation of unobserved paired outcomes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np

CHECK='d5cf225f13e9f940c26a443e09e258a1bc4f2865c598cab7ea78ca42759a677f'
NAMES={'ratio':'原比值','raw':'原差值','cal_ratio':'校准比值','calibrated':'校准差值','reference_change':'校准差值，改用第二组参照'}
TIMES=('32','64','96','128')


def read(root):
    def load(file,sig):
        x=(root/file).read_bytes()
        assert hashlib.sha256(x).hexdigest()==sig
        return json.loads(x)
    d=load('forkPrice76.json',CHECK)
    for file,sig,r in [('cycle76formal.json','first','ratio'),('head76formal.json','base','second')]:
        z=load(file,d[sig])
        c,v=z['statistics']['averages'][-1][:2]
        assert d[r]==v/c
    pp=d['partitions']
    assert len(pp['folds'])==4 and all(0<s['n']<9857 and sum(s['count'])==s['n'] for s in pp['folds'])
    assert sum(q['n'] for q in pp['folds'])==3*pp['combined']['n']==3*9857
    assert pp['combined']['prior']==128 and len(pp['combined']['scale'])==30
    b=d['table']
    assert b['all']['groups']==128 and sum(b[t]['eligible'] for t in TIMES)==b['all']['eligible']
    for name in NAMES:
        z=b['all']['lists'][name]
        for a in ('available','n','limit','zero','thin'):
            assert sum(b[t]['lists'][name][a] for t in TIMES)==z[a]
        assert 0<=z['zero']<=z['thin']<=z['n']<=3072 and z['available']<=z['n']
        for k in NAMES:
            assert z['overlap'][k]==sum(b[t]['lists'][name]['overlap'][k] for t in TIMES)
            assert z['overlap'][k]==b['all']['lists'][k]['overlap'][name]
        for a in ('raw','estimated'):
            np.testing.assert_allclose(z[a],np.sum([b[t]['lists'][name][a] for t in TIMES],axis=0))
    for key,r in b['all']['bounds'].items():
        assert r['bound']<=r['best']+1.e-11 and r['best']<=r['fixed']+1.e-11
        assert r['fine']<=r['coarse']+1.e-11
        z=b['all']['lists']['raw' if key=='p' else 'calibrated']
        g,t=z['raw' if key=='p' else 'estimated']
        np.testing.assert_allclose((1+t/(128*3840*d['c']))*(1-g/(128*3840*d['v'])),r['fixed'])
    return d


def render(root):
    d=read(root)
    b=d['table']
    table=b['all']
    q=table['lists']['calibrated']
    prob=table['bounds']['pred']
    print('# 分裂名额有限时，怎样扣除副本的步数成本\n')
    print(f"给定同一套预测，把每步成本固定在 {d['ratio']:.2f} 后，名单的目标值距离预测最优值最多相差不分裂基准的 {np.ceil(1.e8*prob['fine'])/1.e6:.6f}%。校准预测本身对名单的影响大得多。校准后的差值法选出 {q['n']:,} 个来源，其中 {q['n']-q['overlap']['raw']:,} 个不在原差值法的名单中。")
    print(f"\n这份核查只回答名单怎么变。校准差值法有 {q['n']-q['available']:,} 个来源缺少双路结果，不能用已测交集估计整份名单的真实收益。")
    print(r"""
## 固定名额下的目标

用 [72,000 轮冻结策略](FORK_HEAD_RESULT_CN.md)的 64 批动作前记录。每卡每批从 3,840 个开局里保留走到决策时刻的首局，最多选 24 个来源，每个来源额外走一路。两卡合计 128 份候选表。以不分裂一次开局的平均步数 $C$ 和梯度方差迹 $V$ 为基准。$g_i$ 是多走一路能省下的梯度方差，已计入开局权重平方，$d_i$ 是所需步数。

假设每个来源的预测节省量非负且可相加，额外步数也可相加。一次决策集合 $S$ 的归一化目标为

$$
x=\frac{\sum_{i\in S} d_i}{NC},\quad y=\frac{\sum_{i\in S}g_i}{NV},\quad F(S)=(1+x)(1-y),\quad N=128\times3840.
$$

在 $y<1$ 的范围内，$\log F$ 对 $(x,y)$ 是凹函数。设 $S_*$ 是全局最优，若有可行名单使它在 $S_*$ 的切平面更低，该名单的实际目标也更低，与最优矛盾。因此最优名单一定也使这个切平面最小。按卡和批次对下式降序选正值，零分和并列允许取舍，即可覆盖这个条件。

$$
g_i-\lambda d_i,\qquad
\lambda=\frac{V}{C}\frac{1-y_*}{1+x_*}.
$$

反过来，满足这个条件的名单未必达到最优。实际使用与名单无关的 $\lambda_0=V/C$，可直接界定近似损失。令 $A$ 最小化 $x-y$，将 $F$ 展开有

$$
0\le F(A)-F(S_*)\le x_{\max}y_{\max}-x_A y_A.
$$

两个最大值分别取各卡各批预测步数和节省量最大的 24 个再求和。更紧的界来自 $y\le b(u)+ux$，其中 $b(u)$ 是 $y-ux$ 的名单最大值。取 $u$ 从 $(1-y_{\max})/(1+x_{\max})$ 到 1 的九个等距值，再加入 $y\le y_{\max}$。对这些上界取最小值，代回 $F$ 得分段凹的下界，在端点与交点中找到最小值。下表误差上界向上取整到百分数小数点后六位。仅计给定预测下的优化误差，不含预测误差、训练波动或线上连续借道的相互影响。
""")
    print('| 预测 | 最大额外步数占比 | 最大节省占比 | 粗界，占基准 | 更紧的界，占基准 |')
    print('|---|---:|---:|---:|---:|')
    for key,title in [('p','原预测'),('pred','留出校准')]:
        z=table['bounds'][key]
        print(f"| {title} | {100*z['xmax']:.3f}% | {100*z['ymax']:.3f}% | {np.ceil(1.e8*z['coarse'])/1.e6:.6f}% | {np.ceil(1.e8*z['fine'])/1.e6:.6f}% |")
    print(f"\n每步成本用第 3,000–3,063 批参照估计，$C={d['c']:.3f}$，$V={d['v']:.3f}$，比值 {d['ratio']:.5f}。另用第 4,000–4,063 批的参照比值 {d['second']:.5f} 检查名单敏感性。")
    print("\n## 在有两条后缀的来源上检查预测\n")
    print('第 4,000–4,063 批按连续四批为一组，轮流分成四折。每组包含 32、64、96、128 步四个决策时点，同一批两卡落在同一折。每次用其余三折拟合倍率，在留出折预测。四种原规则选出的来源在同一批内取并集去重。')
    print('\n按原预测节省量的 1,000、3,000、6,000、12,000、24,000 和预测步数的 16、32、64、128 分成 30 格，等于边界的归入右侧。分别将格内实测和除以预测和，用 128 个样本的强度向全局倍率收缩。空格使用全局倍率，节省量倍率最低为零，步数预测限制在 1 至 350。')
    print('\n| 来源 | 数量 | 原预测 | 校准后 | 实测 | 原平均绝对误差 | 新平均绝对误差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for key,title in [('all','已测并集'),('old','原比值名单')]:
        row=d['partitions']['labels'][key]
        for j,val in enumerate(('节省量','额外步数')):
            print(f"| {title}，{val} | {row['n']:,} | "+' | '.join(f'{row[k][j]:,.2f}' for k in ('before','after','observed','before_mae','after_mae'))+' |')
    print('\n## 动作前的完整候选池\n')
    print(f"重建 {table['eligible']:,} 个可选来源。比值法取 $g/\\max(8,d)$，差值法取 $g-\\lambda_0d$，均只取正分。表中校准后步数是预测值。样本少的一格指该折校准时同格不足 32 对，空格也计入。")
    print('\n| 规则 | 选出 | 与原比值重合 | 与校准差值重合 | 已测两路 | 同格样本少 | 空格 | 平均预测步数（校准后） |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,title in NAMES.items():
        z=table['lists'][name]
        print(f"| {title} | {z['n']:,} | {z['overlap']['ratio']:,} | {z['overlap']['calibrated']:,} | {z['available']:,} | {z['thin']:,} | {z['zero']:,} | {z['estimated'][1]/z['n']:.1f} |")
    print('\n| 已过步数 | 候选 | 校准差值选出 | 与原比值重合 | 与原差值重合 | 已测两路 |')
    print('|---:|---:|---:|---:|---:|---:|')
    for t in TIMES:
        z=b[t]['lists']['calibrated']
        print(f"| {t} | {b[t]['eligible']:,} | {z['n']:,} | {z['overlap']['ratio']:,} | {z['overlap']['raw']:,} | {z['available']:,} |")
    print('\n校准集来自旧规则选中的样本。即便一个格子已有较多样本，格内新旧名单仍可能在任务、权重、梯度大小等方面不同。平均误差下降只说明在旧样本上有改善，真实节省量要另收独立分支验证。')
    print('\n[原始汇总](forkPrice76.json) · [名单重建](price_compare.py) · [校准](fork_calibrate.py) · [上下界](fork_price.py) · [穷举测试](test_fork_price.py) · [分折和边界测试](test_fork_calibrate.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
