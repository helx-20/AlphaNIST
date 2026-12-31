"""Render the exploratory noise-by-data comparison. Keep the main interval families separate."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import numpy as np
from pick_gap import contrasts, AGES, CODES, NAMES, LEVELS, SEED


def read(root):
    data = json.loads((root/'pickGap118.json').read_bytes())
    assert (data['trials'],data['slots'],data['draws'],data['seed'])==(102400,37530,5000,SEED)
    assert tuple(data['models']) == CODES and tuple(data['ages']) == AGES and tuple(data['scales']) == LEVELS
    assert len(data['files']) == 7
    for name, pin in data['files'].items():
        assert Path(name).name == name and sha256((root/name).read_bytes()).hexdigest() == pin
    count = np.array(data['counts'])
    assert count.shape == (3,5,3,2,4) and (count.sum(0) == 20480).all()
    terms = contrasts(count[0]*(100./20480))
    assert data['family'] == len(terms) == len(data['items']) == 48
    for k, x in terms.items():
        q = data['items'][k]
        np.testing.assert_allclose(x, q['pp'], atol=1.e-12)
        np.testing.assert_allclose(q['joint'], x+np.array([-1,1])*q['se']*data['critical'], atol=1.e-12)
    return data, count


def render(root):
    data, count = read(root)
    r = data['items']
    def ci(key):
        item = r[key]
        l,h = item['joint']
        return f"{item['pp']:+.4f} [{l:+.4f}, {h:+.4f}]"
    def pair(y):
        return y[...,0]-y[...,1]
    success = pair(count[0])
    d = success[:,2,1]-success[:,2,0]
    assert d.tolist() == [-36,14,22,-22,127] and d.sum()==105
    assert (r['R_all_90']['joint'][0] < 0 < r['R_all_90']['joint'][1]
            and r['R_plugMinusOthers_90']['joint'][0] > 0
            and r['R_plugMinusOthers_avg']['joint'][0] < 0 < r['R_plugMinusOthers_avg']['joint'][1])
    print('# 把噪声缩到六成，为什么九万轮选片的优势又出现了')
    print(f"\n**九万轮的变化集中在 RJ45。** 以同采集量的随机选片为对照，按优势选片在原噪声下少成功 117 次，六成下多成功 10 次，前后相差 127 次。其他四项合计反向变化 22 次。"
          f"全体净变化 +105 次，折成 {ci('R_all_90')} 个百分点，仍不能确认整体差距随噪声变化。")
    print('\n## 同一批试次的前后差')
    print('\n每列先算按优势选片减随机选片的成功次数。每个任务 20,480 次，两种方法都先采四倍训练数据再用四分之一更新。'
          '减小噪声时保留同一模型，只在评测副本上把各自的八维动作标准差乘 0.6，所以两个模型的实际标准差仍会不同。')
    print('\n| 任务 | 86 原 | 86 六成 | 88 原 | 88 六成 | 90 原 | 90 六成 | 90 差值变化 |')
    print('|---|'+'---:|'*7)
    for j, label in enumerate(('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45','合计')):
        row = success[j] if j < 5 else success.sum(0)
        print('| '+label+' | '+' | '.join(f'{x:+d}' for x in [*row.ravel(),row[-1,1]-row[-1,0]])+' |')
    print('\n九万轮 RJ45 的差值变化可以拆成安全失败和超时。下表是实际次数，每行 20,480 次。')
    print('\n| 选法 | 噪声 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---|---:|---:|---:|')
    for i, name in enumerate(('按优势','随机')):
        for k, level in enumerate(('原噪声','六成')):
            print(f'| {name} | {level} | '+' | '.join(f'{v:,}' for v in count[:,4,2,k,i])+' |')
    z = -np.diff(pair(count[1:,4,2]),axis=-1).ravel()
    assert z.sum() == d[-1]
    print(f'\n安全失败减少的组间差贡献 {z[0]:+d} 次，纯超时贡献 {z[1]:+d} 次。不能据此认定具体哪一维动作或哪一次接触造成变化。')
    print('\n## 差距随噪声改变了多少')
    print('\n统一算（六成下按优势选减对照）减（原噪声下按优势选减对照），单位为成功率百分点。正数表示按优势选的相对成绩在六成下更好。'
          '“两者之差”是 RJ45 的变化减其余四项的平均变化，每项均以自身分母计算。各格为估计与 95% 同时区间。')
    for code, label in zip(CODES[1:],('同采集量随机选片','常规训练','动态重开'),strict=True):
        print(f'\n### 与{label}比较')
        print('\n| 范围 | 86 千轮 | 88 千轮 | 90 千轮 | 三点均值 |')
        print('|---|---:|---:|---:|---:|')
        for k, name in zip(NAMES,('五项','RJ45','另四项','两者之差'),strict=True):
            print('| '+name+' | '+' | '.join(ci(f'{code}_{k}_{v}') for v in (86,88,90,'avg'))+' |')
    print('\n**另四项与 RJ45 的差异只在九万轮这一点得到支持，不能推广到全程。** 这里说的是相对同采集量随机选片的结果。'
          '另两个参照每轮只需四分之一的仿真量。')
    print(f"\n本表是在看到九万轮结果后进行的解释性复算，保留[原噪声主比较](PICK_LONG_RESULT_CN.md)、[六成噪声比较](PICK_SCALED_RESULT_CN.md)与九万二千轮的独立判据。"
          f"核对 120 份五库原件，逐一匹配模型、任务、初态和道次。按库和任务分层对 37,530 个初态配对重抽 5,000 次，保留同一初态的全部重复。"
          f"三组对照、四种范围、四个时间汇总共 48 项，随机种子 {SEED}，最大标准化偏差临界值 {data['critical']:.5f}。区间仅反映测试初态的抽样波动，未校正事后选题。")
    print('\n[计算](pick_gap.py) · [对照表](pickGap118.json) · [复核示例](test_pick_gap.py)')


if __name__ == '__main__':
    render(Path(sys.argv[1]))
