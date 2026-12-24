"""Render the weighted success of a second draw, conditional on a failed draw."""
from pathlib import Path
import json
import sys

from global_diversity import NAMES
from state_risk import digest
from uniform_partner import KINDS, METHODS, SOURCES, FIELDS

TITLES = {**NAMES, 'pooltree': '固定风险（两组共用）'}
ORDER = ('flatplain',) + METHODS[:-1]


def rate(z):
    return f'{100*z:.2f}%'


def validate(folder):
    d = json.loads((folder/'uniformPartner63.json').read_bytes())
    for k, file in (('transfer', 'uniformTransfer63.json'), ('budget', 'uniformBudget63.json')):
        assert digest(folder / file) == d[k]
    ref = json.loads((folder/'uniformBudget63.json').read_bytes())
    assert d['metrics'] == list(FIELDS)
    assert list(d['windows']) == list(map(str, range(55, 60)))
    for age, win in d['windows'].items():
        assert len(win['by_rank']) == 2 and sum(c[0] for c in win['by_rank']) == win['starts']
        assert set(win['methods']) == set(ORDER)
        for m, z in win['methods'].items():
            base = ref['windows'][age]['methods'][m]['equal_steps']
            assert abs(win['steps'] - base['totals'][3]) < 1.e-5
            for origin in SOURCES:
                for i, c in enumerate(KINDS):
                    r = z[origin][c]
                    f, miss, never, some, success = [r['raw'][k] for k in FIELDS]
                    assert abs(f - miss - never - some) < 1.e-6 and f > miss >= 0 and never >= 0
                    assert abs(r['per_step'][0] - base['per_10k'][i]) < 1.e-8
                    assert 0 <= success <= some
                    assert abs(miss / f - r['missing']) < 1.e-10
                    assert abs(r['mixed_share'] - some / (f - miss)) < 1.e-10
                    assert abs(r['probability'] - success / (f - miss)) < 1.e-10
                    assert abs(r['per_step'][4] - success * 10000 / win['steps']) < 1.e-8
    return d['windows']


def render(folder):
    data = validate(folder)
    final = data['59']['methods']
    def info(m, origin='same', kind='all'):
        return final[m][origin][kind]
    def end(m):
        return rate(info(m)['probability'])
    def delta(m):
        return info(m)['per_step'][4] - info('flatplain')['per_step'][4]
    print('# 一个初态出现失败时，同槽其他局有多少成功？')
    print(f"\n在均匀 PPO 最后关熵的一千轮，取一局失败，再从同卡、同初态槽的其他记录中等概率取一局，"
          f"第二局成功的比例为 **{end('flatplain')}**。按更新风险和逐槽历史两张不分裂的开局表重新加权，比例分别为 **{end('flowplain')}**、**{end('histplain')}**。")
    print(f"\n重采样让失败更集中在容易反复失败的场景。但按每万仿真步计算，更新风险和逐槽历史预计仍比均匀多遇到 "
          f"{delta('flowplain'):.3f} 和 {delta('histplain'):.3f} 个“失败与成功配对”的开局。只衡量训练资料中的成败混合，不能据此判断是否更容易学会。")
    print('\n## 第 58,000 到 59,000 轮，按相同步数折算')
    print(f"\n本段保留 {data['59']['starts']:,} 个完整开局、{data['59']['steps']:,} 个仿真步。第一列数值包含全部失败。"
          '第二列把每个失败乘同槽其他局的成功比例，缺少其他局时不计。后三列把有对照的失败作为分母。')
    print('\n| 开局表 | 每万步失败 | 每万步配对成功 | 同卡至少成功过一次 | 同卡随机配一局成功 | 另一卡随机配一局成功 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ORDER:
        r = info(m)
        print(f"| {TITLES[m]} | {r['per_step'][0]:.3f} | {r['per_step'][4]:.3f} | {rate(r['mixed_share'])} | "
              f"{rate(r['probability'])} | {rate(info(m,'other')['probability'])} |")
    print('\n## 分开看安全失败和纯超时')
    print('\n下表前两列用同卡同槽，其余列为两种配对缺少对照的失败权重比例。若同槽没有第二局，该局不进入配对成功率的分母。')
    print('\n| 开局表 | 安全失败配到成功 | 纯超时配到成功 | 同卡缺对照 | 另一卡缺对照 |')
    print('|---|---:|---:|---:|---:|')
    for m in ORDER:
        print(f"| {TITLES[m]} | {rate(info(m,'same','safety')['probability'])} | {rate(info(m,'same','timeout')['probability'])} | "
              f"{100*info(m)['missing']:.4f}% | {100*info(m,'other')['missing']:.4f}% |")
    print('\n## 各千轮内随机配一局成功的比例')
    print('\n| 开局表 | 至 55,000 | 至 56,000 | 至 57,000 | 至 58,000 | 至 59,000 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ORDER:
        print('| ' + TITLES[m] + ' | ' + ' | '.join(rate(w['methods'][m]['same']['all']['probability']) for w in data.values()) + ' |')
    print('\n## 计算与范围')
    print(r"""
在每段的一张卡上，槽 $i$ 有 $N_i$ 个合格开局、$S_i$ 次成功。对其中任一失败，排除本局后，从其余局中等概率取一局，配到成功的比例为 $S_i/(N_i-1)$。另一卡对照改用另一卡的 $S_i/N_i$。同卡没有第二局、另一卡没有同槽记录时，分别记为缺对照。这个计算枚举所有可能配对的均值，不再随机抽取。每个失败只贡献一次，不按可能配对数重复计数。

沿用[均匀训练记录的对照方法](UNIFORM_BUDGET_CN.md)。每千轮按开局时刻截去末尾 350 步，按卡排除建表已用的抽样序号。每次失败使用当时已生效的全库开局表，按目标抽样概率除以均匀开局概率重新加权。各时段再按估计局长折算至相同仿真步数。分裂组只取其初态表，配对中没有复制中途状态。所有失败数与此前同预算估计逐段核对。

其他局可以早于或晚于这次失败，均在同一千轮内。槽号相同不保证动作噪声、材质或当时策略完全相同。其他局的成功只用于事后统计，不进入训练或方法选择。这些数据无法估计重置后立即再试的成功率，也无法判断一个槽是否永远无法成功。

[计算](uniform_partner.py) · [逐对枚举测试](test_uniform_partner.py) · [分段计数和分母](uniformPartner63.json)""".rstrip())


if __name__ == '__main__':
    render(Path(sys.argv[1]))
