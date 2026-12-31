"""Relate step size to out-of-pool prediction and separate radius from direction."""
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
from subset_pairs import check, METHODS, PIN


def off(g):
    n = len(g)
    return (g.sum()-g.trace()) / (n*(n-1))


def predict(x, g):
    # Leave one pool out with an intercept. Use the same pools in the null model.
    n = len(g)
    assert n >= 4 and x.shape == (n,) and g.shape == (n, n)
    a = x-x.mean()
    assert a@a > 0
    h = np.full((n, n), 1/n) + np.outer(a, a)/(a@a)
    assert np.diag(h).max() < 1-1.e-8
    b = (np.eye(n)-h)/(1-np.diag(h))[:, None]
    sq = np.einsum('ij,ij->i', b @ g, b)
    null = (np.diag(g)-2*g.mean(1)+g.mean())*(n/(n-1))**2
    assert null.mean() > 0 and sq.min() > -1.e-10
    return 1-sq.mean()/null.mean()


def parts(g, lr, perm):
    n = len(lr)
    r = np.sqrt(np.diag(g))
    assert r.min() > 0 and perm >= 0 and np.isfinite(g).all()
    radial = r.var(ddof=1)
    scale = off(np.outer(r, r))
    bend = 1-off(g)/scale
    angle = scale*bend
    gross = radial+angle
    pool = gross-perm/8
    np.testing.assert_allclose(gross, np.diag(g).mean()-off(g), atol=1.e-13)
    return dict(rate=lr.mean(), rate_sd=lr.std(ddof=1), radius=r.mean(),
                radial=radial, scale=scale, bend=bend, angle=angle,
                gross=gross, correction=-perm/8, pool=pool,
                magnitude=predict(lr, np.outer(r, r)), vector=predict(lr, g))


def delta(a, b):
    d = dict(radial=a['radial']-b['radial'],
             norm_product=(a['scale']-b['scale'])*(a['bend']+b['bend'])/2,
             direction=(a['bend']-b['bend'])*(a['scale']+b['scale'])/2,
             correction=a['correction']-b['correction'])
    np.testing.assert_allclose(sum(d.values()), a['pool']-b['pool'], atol=1.e-13)
    return d


def read(root):
    raw = (root/'subsetGram97formal.json').read_bytes()
    assert sha256(raw).hexdigest() == PIN
    d = json.loads(raw)
    p = json.loads((root/'subsetPair97.json').read_bytes())
    assert p['gram'] == PIN and p['methods'] == METHODS
    assert p['program'] == sha256(Path(__file__).with_name('subset_pairs.py').read_bytes()).hexdigest()
    g = np.asarray(p['pairs'])
    check(d, g)
    w = np.array([v['order'] for v in d['rows']])
    x = np.array([v['cards'][0]['rate'] for v in d['rows']])
    assert x.shape == (96, 3, 20) and x.min() > 0
    s = json.loads((root/'subsetResults97.json').read_bytes())['pieces']['update']
    def calc(ids):
        return [parts(g[j][np.ix_(ids, ids)], x[ids, j, :].mean(1), w[ids,j].mean())
                for j in range(3)]
    idx = np.arange(len(w))
    q = calc(idx)
    np.testing.assert_allclose(w.mean(0), s['permutation'])
    np.testing.assert_allclose([v['pool'] for v in q], s['pool'])
    extra = (s['pool'][2]-s['pool'][0])/(s['variance'][2]-s['variance'][0])
    jack = [calc(np.delete(idx, i)) for i in idx]
    return q, delta(q[2], q[0]), extra, jack


def render(root):
    q, diff, extra, jack = read(root)
    print('# 首个梯度更稳定，为什么完整更新仍然更分散')
    print(f"\n**新增的参数方差有 {100*extra:.1f}% 来自换池。** 用每池 8 次更新的平均学习率预测该池平均位移，"
          f"在新选法 X 下，对位移长度的留一预测误差比只用均值低 {100*q[2]['magnitude']:.2f}%，"
          f"对完整位移向量的预测误差变化为 {-100*q[2]['vector']:+.2f}%。学习率与步幅相关，但不足以解释更新方向的分散。")
    print("\n[原检验](SUBSET_RESULT_CN.md)的 96 个双卡池，每池 4 份候选，每份打乱两次。"
          "C 按原顺序，B 平衡分组，X 可以在不同名单中重复使用片段。"
          "本次重读存下的参数变化，不重新训练，不改学习率。每池先对 8 次更新求平均。")
    print('\n## 换池时，更新向量的长度和方向各变了多少')
    print('\n| 组别 | 平均长度 | 长度方差 | 两池长度乘积均值 | 加权平均余弦 | 方向项 | 打乱修正 | 换池方差 |')
    print('|---|'+'---:|'*7)
    for name, u in zip('CBX', q):
        row = [u[k] for k in ('radius', 'radial', 'scale')]+[1-u['bend'], u['angle'], u['correction'], u['pool']]
        print('| '+name+' | '+' | '.join(f'{z:.7f}' for z in row)+' |')
    print('\n任取两个不同池，记平均位移长度为 r 和 s、夹角为 θ。两个向量距离的平方除以二，'
          '等于 (r − s)²/2 + rs(1 − cos θ)。对池对取平均，第一项是长度的样本方差。第二项等于长度乘积的平均值乘以（1 − 加权平均余弦），余弦按 rs 加权。'
          '两次打乱的误差仍会出现在 8 次更新的平均中，沿用原表扣去打乱方差的八分之一，单列在最后。')
    print('\n| 新选法 X 减原序 C | 对换池方差差值的贡献 |')
    print('|---|---:|')
    for name, x in zip(('长度方差','两池长度乘积增大','余弦变化','打乱修正'),diff.values()):
        print(f'| {name} | {x:+.8f} |')
    print(f'| 合计 | {sum(diff.values()):+.8f} |')
    print('\n方向项的两个因子按两种替换次序取平均。两池更新长度乘积增大解释了约 80% 的换池方差增量，方向更分散解释了约 20%。池均位移的长度翻倍，不代表不同池共同的平均更新也翻倍。'
          '这些分项指四份名单和两次打乱后的池均值，只有扣回打乱噪声的总和可直接对照原表。')
    print('\n## 学习率能预测哪些变化')
    print('\n| 组别 | 平均学习率（乘十万） | 池间标准差（乘十万） | 长度误差减少 | 向量误差减少 | 删单池后向量误差减少范围 |')
    print('|---|'+'---:|'*5)
    for j, (name, a) in enumerate(zip('CBX', q)):
        v = [u[j]['vector']*100 for u in jack]
        print(f"| {name} | {a['rate']*1.e5:.4f} | {a['rate_sd']*1.e5:.4f} | {a['magnitude']*100:+.2f}% | "
              f"{a['vector']*100:+.2f}% | {min(v):+.2f}% 至 {max(v):+.2f}% |")
    print('\n每次留下一池，用另 95 池拟合带截距的线性回归，自变量为池内 8 次更新、每次 20 步实际学习率的平均。'
          '分别预测位移长度、全部 1,749,136 维策略参数的位移向量。误差减少量为一减留出误差平方和与同样留出时用其余池均值预测的误差平方和之比。负数表示用均值预测更准。'
          '最后一列依次删去一池，在余下 95 池内重做预测，给出敏感性范围，不作置信区间。')
    print('\n学习率由更新过程中的策略变化决定，不能在选片前直接获得。以上是对既有结果的事后分解，不能据此预测修改学习率的效果。'
          '该方法允许部分片段入选概率为零，未通过原有实训条件。')
    print('\n[逐池记录](subsetGram97formal.json) · [池间内积](subsetPair97.json) · [核对程序](subset_pairs.py) · [复算](subset_drift_note.py)')


if __name__ == '__main__':
    render(Path(__file__).parent)
