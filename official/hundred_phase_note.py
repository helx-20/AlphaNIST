"""Descriptive phase tables. All comparisons in the same noise condition use the same paired trials."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np


def read(root,f,h=None):
    raw=(root/f).read_bytes()
    if h is not None:
        assert sha256(raw).hexdigest()==h
    return json.loads(raw)


def short(group):
    return {'scaled':'六成噪声','native':'原噪声','both':'两档合并'}[group]


def show(root,k):
    a=f'hundredPhase{k}.json'
    b=f'hundredShared{k}.json'
    c=f'hundredStable{k}.json'
    final=read(root,c)
    shared=read(root,b,final['source'])
    d=read(root,a,shared['inputs'][a])
    assert k==final['end']==shared['end']==d['end']
    masks=final['masks']
    details=shared['analyses']
    z=details['both_all']
    hard=z['detail']['outside']
    assert hard['trials']==masks['always_other_safety']['trials']
    assert d['ages']==list(range(88,k+1,4))
    print(f'# 续训到 {k} 千轮，超力减少在哪里，哪些失败反复出现？')
    print()
    print('P 沿用原训练库。M 给历史上既成功又失败的初态加份。MR 在同一张表上允许从安全失败前八步重开。每个模型分别用原噪声和自身六成标准差，从五库原始初态各测 102,400 次。')
    print()
    curr=d['groups']['scaled']
    def vector(r):
        x=np.asarray(r).sum(1)
        assert x.sum()==102400
        return x
    v=vector(curr['counts'][str(k)]['MR'])
    m=vector(curr['counts'][str(k)]['M'])
    diff=m-v
    pre=curr['checkpoints']['88_'+str(k)]
    print(f"**同轮比较。** {k} 千轮六成噪声，MR 成功 {v[0]:,} 次，失败 {102400-v[0]} 次。超力 {v[1:6].sum()} 次，其他安全失败 {v[6]} 次，纯超时 {v[7]} 次。相对 M，成功数变化 {v[0]-m[0]:+}，其中少超力 {diff[1:6].sum():+}。")
    print()
    print(f"**跨轮比较。** 六成噪声的 MR 从 88 到 {k} 千轮，原失败转成功 {pre['rescued']} 次，原成功转失败 {pre['lost']} 次，净增 {pre['net']:+} 次。每一轮次的失败有相当部分换了试次。")
    print()
    print('## 只看同一轮次，重开组相对从头练多成功多少次')
    print()
    print('每一项均以正数表示改善。前 8 步指测试从原始初态开始后的前 8 个动作。最后三列之和等于多成功次数。')
    print()
    print('| 推理条件 | 千轮 | 多成功 | 少首步超力 | 少 2–5 步超力 | 少 6–8 步超力 | 少 9–32 步超力 | 少 33 步起超力 | 少超力合计 | 少其他安全失败 | 少超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key,g in d['groups'].items():
        for age,t in g['counts'].items():
            dv=vector(t['M'])-vector(t['MR'])
            assert dv[1:].sum()==-dv[0]==g['training'][age]['M']['net']
            print(f'| {short(key)} | {age} | '+' | '.join(f'{x:+}' for x in [-dv[0],*dv[1:6],dv[1:6].sum(),*dv[6:]])+' |')
    print()
    print('## 同一条 MR 训练线，与 88 千轮逐次配对')
    print()
    print('| 推理条件 | 千轮 | 超力 | 其他安全失败 | 纯超时 | 总失败 | 挽回 | 新增失败 | 净多成功 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key,g in d['groups'].items():
        for age,t in g['counts'].items():
            x=vector(t['MR'])
            pair=g['checkpoints'].get('88_'+age)
            rest='— | — | —' if pair is None else f"{pair['rescued']} | {pair['lost']} | {pair['net']:+}"
            print(f'| {short(key)} | {age} | {x[1:6].sum()} | {x[6]} | {x[7]} | {x[1:].sum()} | {rest} |')
    print()
    print('## 所有列都失败的试次')
    print()
    print('一列指一个模型在一档噪声的整套评测。每一行只用同一试次在所列条件下的交集。首步超力是始终超力的子集。混合是超力、其他安全失败、超时三类间发生过变化。')
    print()
    print('| 推理条件 | 训练线 | 列数 | 总是失败 | 其中始终超力 | 其中始终首步超力 | 始终其他安全失败 | 始终超时 | 混合 | 不同初态数 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key,r in details.items():
        noise,method=key.split('_')
        title='三组' if method=='all' else 'MR'
        print(f"| {short(noise)} | {title} | {r['n']} | {r['all_failed']} | {r['always_contact']} | {r['always_first']} | {r['always_outside_or_abnormal']} | {r['always_timeout']} | {r['mixed']} | {r['detail']['all']['slots']} |")
    print()
    r=masks['always_other_safety']
    print(f"三组、两档、全部轮次合并，{z['all_failed']} 个试次始终失败。其中 {r['trials']} 个试次始终是其他安全失败，来自 {hard['slots']} 个不同初态。直接核对终止标志，有 {r['outside_all']} 个每次均越界，{r['abnormal_ever']} 个触发过异常。{r['last_step_at_most'][3]} 个每次都在前 32 步内终止，{r['same_time']} 个连终止步数都相同。")
    print()
    h=z['detail']['all']
    print(f"重复失败涉及 {h['slots']} 个初态。{h['singletons']} 个每列只试一次，{h['some_success']} 个初态另有成功试次，{h['all_failed_repeated']} 个初态每列有多次试验且全部失败。不能据有限次重复把初态判定为无解。")
    print()
    print('## 解读范围')
    print()
    print('超力优先于越界、异常和装配成功。未触发安全失败也没有成功、达到 375 步才计纯超时。先逐库核初态、任务、道次、槽号和结局，再合并同一库同一任务的相同初态。不同模型即使从同一试次出发也可能走向不同轨迹。这里没有逐帧接触姿态，也不能把跨轮同编号视为独立复验。')
    print()
    print('本页仅作描述。原噪声和六成噪声的正式比较仍按各自登记的窗口执行。五库没有用于挑出要多练的训练起点。')
    print()
    print(f'[逐任务转移矩阵]({a}) · [跨方法交集]({b}) · [终止步号]({c}) · [核验代码](hundred_phase.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]),int(sys.argv[2]))
