"""Render the exploratory six-arm test without selecting one data arm."""
from pathlib import Path
import json
from return_effect import PAIRS,LEVELS,SEED,digest


def write(folder):
    file=folder/'returnEffect88.json'
    x=json.loads(file.read_bytes())
    assert x['family']==24 and x['slots']==37530 and x['seed']==SEED and x['trials']==102400
    assert len(x['inputs'])==5 and all(digest(folder/f)==h for f,h in x['inputs'].items())
    title={'MR':'加一倍','DR':'加七倍','PR':'原库'}
    print('# 同样从失败前重开，历史成败混合的初态加多少份更有用\n')
    print('三份数据只改变训练初态的份数。这里把从最近一次安全失败前八步继续的组两两相减。直接差回答哪一组成功更多。重开增量差还减去两组从原始位置开始的成功差，回答哪张表加上重开后改善更多。例如加一倍和加七倍的重开增量差为 (MR−M)−(DR−D)。正值表示左侧更高。\n')
    print('看到前三个千轮点后追加的探索分析，原[重开比较](RETURN_RESULT_CN.md)不变。单位是成功率百分点，方括号为 24 项联合的 95% 区间。主表用原噪声，六成噪声只在推理时调整。末表用六成减原噪声，均在 88 千轮。\n')
    for level,heading in zip(LEVELS,('原噪声 85–88 千轮均值','原噪声 88 千轮','六成噪声 88 千轮','88 千轮更换推理噪声后的差值变化'),strict=True):
        print(f'## {heading}\n')
        print('| 数据 | 直接差 | 重开增量差 |')
        print('|---|---:|---:|')
        for a,b in PAIRS:
            cells=[title[a]+' 减 '+title[b]]
            for add in ('','_effect'):
                z=x['items'][f'{level}_{a}_{b}{add}']
                lo,hi=z['joint']
                cells.append(f"{z['pp']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            print('| '+' | '.join(cells)+' |')
        print()
    print('## 原噪声四点平均，每个任务多成功多少局\n')
    print('| 数据 | 比较 | 大齿轮 | 16 毫米销 | 12 毫米销 | 8 毫米杆 | RJ45 | 合计 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for a,b in PAIRS:
        for add,m in (('','直接差'),('_effect','重开增量差')):
            z=x['items'][f'mean_{a}_{b}{add}']['by_task'][0]
            print('| '+' | '.join([title[a]+' 减 '+title[b],m]+[f'{k:+.2f}' for k in (*z,sum(z))])+' |')
    print(f"\n每点 102,400 局，25 个库与任务组合内按初态槽配对重抽 5,000 次，同槽所有组、检查点、噪声一起移动。种子 {SEED}，临界倍数 {x['critical']:.5f}。区间只反映这些曲线的评测初态变化，不能覆盖训练重复或事后选择比较的影响。\n")
    print('[完整结果](returnEffect88.json) · [配对复算](return_effect.py)')


if __name__=='__main__':
    write(Path(__file__).resolve().parent)
