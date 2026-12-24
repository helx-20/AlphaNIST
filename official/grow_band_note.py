"""One explanatory table for the entire split contrast series."""
import json
from pathlib import Path
import sys

import numpy as np

from fixed_five import STAMP, TASKS
from grow_band import design
from state_risk import digest


def unit(x):
    return f'{x:+.3f}'.replace('-', '−') if abs(x) >= 0.0005 else '0.000'


def ci(x):
    return '[' + ', '.join(map(unit, x)) + ']'


def cases(x):
    f = f'{x:+,.0f}' if abs(x - round(x)) < 1.e-8 else f'{x:+,.1f}'
    return f.replace('-', '−') if abs(x) > 1.e-8 else '0'


def validate(d):
    assert d['end'] == 65000 and d['complete'] and d['manifest'] == STAMP
    assert d['tasks'] == list(TASKS) and d['trials'] == 102400 and d['slots'] == 37530
    assert d['reps'] == 5000 and d['size'] == 16 and d['radius'] >= 0
    assert set(d['sources']) == {'global58both.json', 'global59both.json', *(f'grow{i}.json' for i in range(59, 66))}
    order = [[m + str(i) for m in ('flowplain', 'flowtree')] for i in (58, 59)]
    order += [[m + str(i) for m in ('growplain', 'growtree')] for i in range(59, 66)]
    assert d['order'] == order
    assert set(d['counts']) == {k for row in order for k in row}
    for c in d['counts'].values():
        assert c['clean'] + c['timeout'] + c['safety'] == 102400
    effects = d['comparisons']
    terms = design(65)
    assert set(effects) == set(terms)
    for label, w in terms.items():
        z = effects[label]
        assert z['coefficients'] == w.tolist()
        for col, key in [('net', 'clean'), ('safety', 'safety'), ('timeout', 'timeout')]:
            delta = [d['counts'][b][key] - d['counts'][a][key] for a, b in order]
            assert abs(w @ delta - z[col]) < 1.e-8
        for key in ('tasks', 'banks'):
            assert len(z[key]) == 5 and abs(sum(z[key]) - z['net']) < 1.e-8
        assert abs(z['net'] / 1024 - z['pp']) < 1.e-10
        np.testing.assert_allclose(z['joint'], z['pp'] + d['radius'] * np.array([-1, 1]), atol=1.e-10, rtol=0)
        assert z['individual'][0] <= z['individual'][1]
    return effects


def render(d):
    e = validate(d)

    def report(name, tag):
        z = e[name]
        return f"| {tag} | {cases(z['net'])} | {cases(z['safety'])} | {cases(z['timeout'])} | {unit(z['pp'])} | {ci(z['individual'])} | {ci(z['joint'])} |"

    def wording(k):
        a = e[k]
        return f"{cases(a['net'])} 局（{unit(a['pp'])} 个百分点，同时区间 {ci(a['joint'])}）"

    def header():
        return ['| 比较 | 成功 | 安全失败 | 纯超时 | 差值 | 逐项 95% 区间 | 同时 95% 区间 |',
                '|---|---:|---:|---:|---:|---:|---:|']

    def gap(a):
        return d['counts'][f'flowtree{a}']['clean'] - d['counts'][f'flowplain{a}']['clean']

    def list_ages():
        return '、'.join(f'{i},000' for i in range(59, 66)
                        if not (e[f'level{i}']['joint'][0] <= 0 <= e[f'level{i}']['joint'][1]))

    ages = list_ages()
    verdict = f'七个延训点中，{ages} 轮的组间差同时区间不含零。' if ages else '七个延训点的组间差同时区间都包含零。'
    out = ['# 加分裂与不分裂的差距在延训中如何变化？', '',
           f"两个版本都更新 criticality。加分裂组减去不分裂组，在 59,000 至 64,000 轮的六个开熵检查点平均为 **{wording('open_mean')}**。关熵收尾的 65,000 轮为 **{wording('level65')}**。{verdict}", '',
           '五张固定表共 102,400 局。各表、各任务等权。成功、安全失败和纯超时三列是相差的局数，三者相加为零。成功差为正表示加分裂组多成功。后面三列单位均为百分点。', '',
           '## 同一轮次的组间差', '', *header()]
    out += [report(f'level{i}', f'{i},000' + ('（关熵）' if i == 65 else '')) for i in range(59, 66)]
    out += [report('open_mean', '前六点平均'), '', '## 相对较早检查点的差距变化', '',
            f'原训练第 58,000 轮加分裂组相差 {cases(gap(58))} 局。下面的前七行把每一轮的两组差距减去该起始差距。最后一行用延训 65,000 轮减去原训练已关熵的 59,000 轮（组间差 {cases(gap(59))} 局）。', '', *header()]
    out += [report(f'change{i}', f'{i},000 比 58,000') for i in range(59, 66)]
    out += [report('closed_change', '两个关熵终点'), '', '## 如何读区间', '',
            '两组从各自 58,000 轮的策略重启，各训练一次。曲线上的差距还受起点和训练波动影响。比较两个关熵终点时，训练长度、重启和风险模型更新次数也不同。', '',
            '在看到延训前两点后确定这 16 项描述性比较。每次按测试表和任务重抽初态槽，保留同槽重复局，18 份策略同时使用同一组抽样结果。重抽 5,000 次。逐项区间用各自的 2.5% 和 97.5% 分位数，同时区间用每次 16 项差值的最大绝对偏差的 95% 分位数作为共同半宽。', '',
            '这些区间只反映固定策略下的评测波动，不能排除训练种子、重复使用五库及看过前两点后确定比较的影响。开熵平均数对六个检查点等权，不能视为六次独立训练。保留第 65,000 轮各自相对[同预算均匀 PPO](FLAT_CN.md)的主比较。', '',
            '[延训曲线](GROW_EVAL_CN.md) · [结果和分任务计数](growBand65.json) · [联合计算](grow_band.py) · [测试](test_grow_band.py)']
    return '\n'.join(out)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    doc = json.loads((folder / 'growBand65.json').read_bytes())
    result = render(doc)
    assert all(digest(folder / k) == v for k, v in doc['sources'].items())
    print(result)
