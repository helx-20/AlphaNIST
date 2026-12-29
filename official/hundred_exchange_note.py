import sys
from pathlib import Path
import numpy as np
from hundred_exchange import read,digest,analyze

root=Path(sys.argv[1])
end=int(sys.argv[2])
assert end in (92,100)
print('# 晚期失败增加，有多少是原先更早就会失败的试次？')
print()
print('原库 P 换成加一倍混合初态 M 后，85–88 千轮四点合计多了 331 次晚期安全失败。其中，早败改晚败 22 次，反向 18 次，相抵只多 4 次。另有 328 次净增来自成功和晚败互转，超时与晚败互转净少 1 次。第二窗多出的 164 次里，早晚互转只贡献 1 次。')
print()
print('MR 在 M 上再允许从先前安全失败前八步重开。测评仍从原始初态开始，每个模型每点 102,400 次，用各自原始动作噪声。按同轮、同库、同任务、同槽、同一试验道配对。相同试次不保证后续动作与状态相同。早败指前 32 步的安全失败，晚败指第 33–375 步的安全失败，纯超时单列。以下只做计数，区间见[失败分段表](HUNDRED_TIMING%d_CN.md)。'%end)
for k in ((92,) if end==92 else (92,100)):
    data=read(root/f'hundredExchange{k}.json')
    for file,sha in data['inputs'].items():
        assert digest(root/file)==sha
    for name,v in data['windows'].items():
        a=v['points']
        z=np.array(v['cubes']).sum(0)
        assert analyze(z)==v['pairs']
        print()
        print(f'## {a[0]}–{a[-1]} 千轮，四点合计')
        print()
        print('每格列出左组该结局变为右组晚败的次数、反向次数与净增。三格净增相加等于晚败总差。')
        print()
        print('| 左组→右组 | 早败与晚败 | 成功与晚败 | 超时与晚败 | 晚败总差 | 早败总差 | 超时总差 | 成功总差 |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        for code,d in v['pairs'].items():
            q=np.array(d['table'])
            assert q.sum()==409600
            row=[f'{q[i,2]:,} / {q[2,i]:,} ({q[i,2]-q[2,i]:+,})' for i in (1,0,3)]
            row.extend(f"{d['change'][j]:+,}" for j in (2,1,3,0))
            print('| '+code.replace('_','→')+' | '+' | '.join(row)+' |')
        print()
        t=z.sum(0)
        assert t.sum()==409600
        print('把三组同一批试次放在一起。下表按原库结局拆解 M 到 MR 晚败和成功的互转，两列都受各行原始试次数量影响。')
        print()
        print('| P 结局 | 原试次 | M 晚败、MR 成功 | M 成功、MR 晚败 | 成功净增 |')
        print('|---|---:|---:|---:|---:|')
        for p,c in zip(('成功','早败','晚败','超时'),t,strict=True):
            print(f'| {p} | {c.sum():,} | {c[2,0]:,} | {c[0,2]:,} | {c[2,0]-c[0,2]:+,} |')
