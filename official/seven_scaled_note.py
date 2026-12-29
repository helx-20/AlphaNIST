"""Six-tenths noise at 100k. Report only the predeclared 12 comparisons."""
from seven_note import LABEL,NAME,N,entry,read,HERE,PAIRS
from seven_scaled_stats import ALL,effects
import numpy as np


def render(folder):
    d=read(folder/'sevenScaled97.json')
    raw=read(folder/d['source'],d['sha'])
    assert (d['family'],d['draws'],d['seed'],d['trials'],d['slots'])==(12,5000,970101,N,37530)
    assert tuple(d['keys'])==ALL and raw['scale']==.6
    hits=np.array([d['successes'][k] for k in ALL])
    for k,p in effects(hits*100/N).items():
        v=d['items'][k]
        np.testing.assert_allclose(p,v['pp'],atol=2.e-12)
        np.testing.assert_allclose(v['joint'],p+v['se']*d['critical']*np.array([-1,1]),atol=2.e-12)
    yield '# 十万轮同条件复测，推理时使用各模型六成噪声\n'
    yield '[事前方案](SEVEN_RUN_CN.md) · [原噪声十二点](SEVEN_RESULT_CN.md) · [区间汇总](sevenScaled97.json)\n'
    yield '只将各模型八维动作标准差乘 0.6。七个十万轮模型用[同一张评测卡](SEVEN_SCALE_CN.md)，每组 102,400 次。P、M、MR 的第 3、5 库复用原件，另三库使用相同模型重新评测。以下结果与原噪声分开。D、DR、F、A 是同一加七倍库的四种练法，P 是原库，M、MR 使用加一倍库。\n'
    yield '| 十万轮模型 | 成功率 | 成功 | 未成功 | 安全失败 | 纯超时 |'
    yield '|---|---:|---:|---:|---:|---:|'
    for m in LABEL:
        a=raw['totals'][d['keys'][m]]
        n=a['success']
        s,t=sum(a['safety']),sum(a['timeout'])
        assert n==d['successes'][m] and s+t==N-n
        yield f'| {NAME[m]} | {n*100/N:.4f}% | {n:,} | {N-n:,} | {s:,} | {t:,} |'
    yield '\n'+('达到每 102,400 次最多失败 102 次的点仍需独立复核。' if N-hits[1:].max()<=102 else '七组均未达到 99.9%。')
    yield '\n## 配对成功率差\n'
    yield '| 比较 | 前组净增成功次数 | 百分点差和同时 95% 区间 |'
    yield '|---|---:|---:|'
    for m,n in PAIRS:
        k=m+'_'+n
        diff=d['successes'][m]-d['successes'][n]
        yield f"| {m}−{n} | {diff:+,} | {entry(d['items'][k])} |"
    yield f"\n共 37,530 个初态，按库内任务分层，同槽共同重抽 5,000 次。十二项临界倍数为 {d['critical']:.5f}。区间不含重复训练差异。"


if __name__=='__main__':
    print('\n'.join(render(HERE)))
