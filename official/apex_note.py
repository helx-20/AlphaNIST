"""Generate the exploratory same-device comparison from the verified trial panel."""
from pathlib import Path
import json,sys
import numpy as np
from fixed_five import verify,TASKS
from apex_panel import CODES,ENDS,PAIRS,NAMES,SEED,digest

TITLE={'MR':'常规加份，提前八步','CR':'常规加份，超力三倍，提前八步',
       'DR':'七倍加份，提前八步','F':'七倍加份，提前四步','A':'七倍加份，按上次结果调时点'}


def render(d):
    verify(d)
    assert d['scale']==.6 and d['at']==92000 and tuple(d['codes'])==CODES
    assert tuple(d['order'])==NAMES and tuple(d['reasons']['order'])==ENDS
    assert all(x['logs'][k]['gpu']==1 for x in d['records'] for k in NAMES)
    joint=d['exploratory']
    assert (joint['seed'],joint['draws'],joint['family'])==(SEED,5000,10)
    jobs={m:d['totals'][n] for m,n in zip(CODES,NAMES,strict=True)}
    n=d['trials']
    wins={m:x['success'] for m,x in jobs.items()}
    high=max(wins.values())
    top='、'.join(m for m in CODES if wins[m]==high)
    below='、'.join(a for a in CODES[:-1] if joint['items']['A_'+a]['direction']=='positive')
    above='、'.join(a for a in CODES[:-1] if joint['items']['A_'+a]['direction']=='negative')
    assert n==102400
    print('# 92 千轮五组在六成噪声下的成功率')
    print()
    print(f'本次点估计最高的是 **{top}**，成功 {high:,} 次（{100*high/n:.4f}%），失败 {n-high:,} 次。'
          f'原噪声中选出的动态组 A 在这里失败 {n-wins["A"]:,} 次。')
    print()
    if not below and not above:
        print('十项同时区间下，A 与另外四组均未分出高低。')
    else:
        print('十项同时区间下，' + '，'.join(t for t in [
            'A 高于'+below if below else '', 'A 低于'+above if above else ''] if t)+'。其余与 A 的比较未分出高低。')
    print()
    print('这是看过[原噪声结果](ELEVEN_RESULT_CN.md)后选择的时点。'
          '五组均在同一张卡上按相同的初态和道号评测。推理标准差乘 0.6，动作均值、限幅和成功判定不变。'
          '没有另做训练。它不改变[十万轮的主比较](SEVEN_RUN_CN.md)。')
    print()
    print('## 每组 102,400 次试验')
    print()
    print('|组|开局数据和重开方式|成功率|失败|第 1–5 步超力|第 6–32 步超力|第 33 步起超力|其他安全失败|纯超时|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,w in wins.items():
        q=np.asarray(d['reasons']['counts'][m])
        assert q.shape==(6,5) and q.sum()==n and q[0].sum()==w and q[0].tolist()==jobs[m]['by_task']
        print(f'|{m}|{TITLE[m]}|{100*w/n:.4f}%|{n-w:,}|'+
              '|'.join(f'{v:,}' for v in q[1:].sum(1))+'|')
    print()
    print('常规和七倍分别在原库之外补入一倍、七倍份数，重开均只用于训练。'
          '超力三倍只作用在分配额外份数的分数上。测试从五库原始初态出发，超力按实际终止时点归类。')
    print()
    print('## 同次配对的成功率差')
    print()
    print('|前组减后组|净增成功局数|差值（百分点）|同时 95% 区间（百分点）|')
    print('|---|---:|---:|---:|')
    for a,b in PAIRS:
        z=joint['items'][b+'_'+a]
        delta=wins[b]-wins[a]
        assert abs(z['pp']-100*delta/n)<1.e-10
        ci=z['joint']
        bounds='不可估' if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
        print(f"|{b} − {a}|{delta:+,}|{z['pp']:+.4f}|{bounds}|")
    print()
    print(f"按五库、任务分层，对 37,530 个初态在组间共同重抽 5,000 次，临界倍数 {joint['critical']:.4f}。"
          '区间反映给定模型和这套评测的抽样波动，没有校正挑选轮次的影响，也不覆盖换训练种子后的差异。')
    print()
    print('## 分任务成功次数')
    print()
    print('|组|'+'|'.join(TASKS)+'|')
    print('|---|'+'---:|'*5)
    for m in CODES:
        print('|'+m+'|'+'|'.join(f'{v:,}' for v in jobs[m]['by_task'])+'|')
    print()
    print('各任务每组 20,480 次。分任务结果和失败原因仅作描述。'
          '详见[补测方案](PEAK_SCALE_CN.md)、[逐库汇总](apexScaleCheck97.json)和[配对计算](apex_panel.py)。')


if __name__=='__main__':
    root=Path(sys.argv[1])
    d=json.loads((root/'apexScaleCheck97.json').read_bytes())
    assert all(digest(root/f)==h for f,h in d['files'].items())
    render(d)
