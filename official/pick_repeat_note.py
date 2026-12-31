"""Report only the registered second-seed contrasts using the paired slot intervals."""
import hashlib,json,sys
from pathlib import Path


def file(root,name):
    return json.loads((root/name).read_bytes())


def diff(r):
    if r['joint'] is None:return '恒定'
    lo,hi=r['joint']
    return f'[{lo:+.4f}, {hi:+.4f}]'


def decision(r):
    if not r['joint']:return '差值恒定'
    a,b=r['joint']
    return '通过' if a>0 else ('反向' if b<0 else '区间含零')


def note(root):
    d=file(root,'pickRepeatAll118.json')
    for name,sha in d['inputs'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    assert d['family']==8 and d['trials']==102400 and d['slots']==37530 and d['seed']==118090
    r=d['items']
    q=d['success']
    assert (q['W85']-q['R85'],q['W86']-q['R86'])==(487,338)
    head=r['Nmean']
    a=sum(q['WN'+str(i)] for i in (85,86))/2
    b=sum(q['RN'+str(i)] for i in (85,86))/2
    assert abs((a-b)/1024-head['pp'])<1.e-10
    print('# 换一对训练种子，按优势抽片段的成功率改善能否复现')
    print(f"""
原噪声下的两点平均判据为**{decision(head)}**。按优势组选入片段后平均成功率 {a/102400:.4%}，同样采四倍再随机选为 {b/102400:.4%}。每 102,400 局相差 {a-b:+,.1f} 次成功，差值 {head['pp']:+.4f} 个百分点，同时区间 {diff(head)}。六成噪声的两点均差为 {r['Smean']['pp']:+.4f} 个百分点，{decision(r['Smean'])}。

## 两次续训的逐点结果

沿用 [复现方案](PICK_REPEAT_CN.md)。两组都从同一个 84 千轮父模型开始，各采 2,097,152,000 步，各用 524,288,000 步更新。按优势组偏向选择优势偏离大、原抽样权重高的 32 步片段，按入选概率校正。随机组等概率抽。第二对种子更换了仿真、训练和片段抽签的随机数。六成档只在评测时将各组自己的八维动作标准差乘 0.6。

| 训练种子 | 噪声 | 千轮 | 按优势成功 | 随机成功 | 成功差 | 按优势失败 | 随机失败 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for h,t,v in [('80、81','原档',''),('90、91','原档','N'),('90、91','六成','S')]:
        for i in ('85','86'):
            x,y=q['W'+v+i],q['R'+v+i]
            print(f'| {h} | {t} | {i} | {x:,} | {y:,} | {x-y:+,} | {102400-x:,} | {102400-y:,} |')
    print("""
## 预先约定的八项比较

前六行均指第二对种子。除最后两行所写的再做差外，方向均为按优势减随机。数值单位均为百分点，正值表示按优势组多成功。

| 比较 | 差值 | 标准误 | 95% 同时区间 |
|---|---:|---:|---|""")
    labels=['原噪声 85 千轮','原噪声 86 千轮','原噪声两点平均','六成噪声 85 千轮','六成噪声 86 千轮','六成噪声两点平均','两点平均组间差，六成减原噪声','原噪声平均组间差，第二对减第一对']
    for k,lab in zip(('N85','N86','Nmean','S85','S86','Smean','scale','seed'),labels,strict=True):
        v=r[k]
        print(f'| {lab} | {v["pp"]:+.4f} | {v["se"]:.4f} | {diff(v)} |')
    print("""
## 第二对种子的失败类型

超力优先于其他安全失败，安全失败优先于超时。各行后三项之和等于本组失败数。第四维是训练得到的标准差，表中不乘推理倍率。

| 千轮 | 噪声 | 方式 | 第四维 | 超力 | 其他安全失败 | 纯超时 |
|---|---|---|---:|---:|---:|---:|""")
    tasks=[]
    for age in ('85','86'):
        p=file(root,'pickRepeatPoint'+age+'.json')
        for m,txt in [('N','原档'),('S','六成')]:
            counts=[]
            for c,name in [('W','按优势'),('R','随机')]:
                cm=c+m
                z=p['totals'][p['codes'][cm]]
                meta=file(root,'pickRepeat118'+cm+age+'.json')
                sd=meta['probe'][p['codes'][cm]]['sigma'][3]
                f=sum(p['force'][cm])
                other=sum(z['safety'])-f
                timeout=sum(z['timeout'])
                assert f+other+timeout==102400-q[cm+age] and min(f,other,timeout)>=0
                print(f'| {age} | {txt} | {name} | {sd:.5f} | {f} | {other} | {timeout} |')
                counts.append(z['by_task'])
            cols=[a-b for a,b in zip(*counts,strict=True)]
            assert sum(cols)==q['W'+m+age]-q['R'+m+age]
            tasks.append('| '+age+' | '+txt+' | '+' | '.join(f'{v:+d}' for v in cols)+' |')
    print("""
## 五项任务分别多成功几次

| 千轮 | 噪声 | 大齿轮 | 16 毫米销 | 12 毫米销 | 圆杆 | RJ45 |
|---|---|---:|---:|---:|---:|---:|""")
    print('\n'.join(tasks))
    print("""
每点每档使用相同五库的 102,400 次试验，按库和任务分层，以 37,530 个初态为单位配对重抽 5,000 次，每层保留原试次数权重。八项共用同一批抽法，区间只含初态抽样波动。两对种子共用同一父模型，不足以精确估计换训练种子的波动。逐项任务、关节标准差和失败类型仅作描述。

复算见 pick_repeat_build.py、pick_repeat_source.py、pick_repeat_scale.py、pick_repeat_panel.py、pick_repeat_stats.py 与 pickRepeatAll118.json。""")


if __name__=='__main__':note(Path(sys.argv[1]))
