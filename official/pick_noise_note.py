"""Describe paired contrasts, including all four backgrounds of the fourth joint intervention."""
from pathlib import Path
from hashlib import sha256
import sys,json
from pick_noise_stats import ORDER,AGES,FIELDS,CELLS

LABEL={'total':'成功率总差','network':'网络及观测归一化','fourth':'仅第四关节噪声',
       'others':'其余七维噪声','noise':'八维噪声合计'}
MAP={'P':'常规组','W':'按优势组','R':'随机片段组'}


def ci(v):
    b=v['joint']
    a='恒定' if b is None else f'[{b[0]:+.4f}, {b[1]:+.4f}]'
    return f"{v['pp']:+.4f} {a}"


def effect(v):
    if v['direction']=='positive':
        return '区间为正'
    if v['direction']=='negative':
        return '区间为负'
    return '区间含零' if v['joint'] else '对所有初态恒定'


def check(d):
    assert tuple(map(tuple,d['cell_order']))==ORDER
    assert d['trials']==102400 and d['slots']==37530 and len(d['records'])==5
    c=d['analysis']
    assert c['family']==len(c['items'])==21 and c['seed']==118472 and c['draws']==5000
    assert len(c['direct'])==32
    totals={k:d['totals'][n]['success'] for k,n in zip(ORDER,d['order'],strict=True)}
    for a in AGES:
        for q,f in FIELDS.items():
            for t in (*f,'total'):
                row=c['items'][f'{q}_{t}_{a}']
                assert abs(row['total_by_outcome'][0]-row['pp']*1024)<1.e-7
            direct=totals['www',a]-totals[q.lower()*3,a]
            assert abs(c['items'][f'{q}_total_{a}']['pp']*1024-direct)<1.e-7
            assert abs(sum(c['items'][f'{q}_{k}_{a}']['pp']*1024 for k in f)-direct)<1.e-7
    for tag,v in c['direct'].items():
        q,b,x,a=tag.split('_')
        if q=='R':
            b+=b[-1]
            x+=x[-1]
        assert v['won']-v['lost']==totals[x,int(a)]-totals[b,int(a)]
    return totals


def note(root):
    d=json.loads((root/'pickNoiseCheck118all.json').read_bytes())
    totals=check(d)
    for name,h in d['files'].items():
        assert sha256((root/name).read_bytes()).hexdigest()==h
    results=d['analysis']
    item=results['items']
    print("""# 按优势取数后，成功率变化来自模型的哪一部分

同轮互换推理时的动作标准差，用同一批开局逐次比较。P 是常规训练，R 从四倍池随机挑片段，W 从四倍池按优势挑片段并校正入选概率。这三组的训练设置与原始成绩都保持不变。只在评测副本上互换参数。
""")
    for letter,labels in FIELDS.items():
        head=item[letter+'_total_mean']
        s=[f"{LABEL[k]} {item[letter+'_'+k+'_mean']['pp']:+.4f}（{effect(item[letter+'_'+k+'_mean'])}）" for k in labels]
        print(f"W 相对{MAP[letter]}，两点平均成功率相差 {head['pp']:+.4f} 个百分点。把所有替换顺序的结果取平均，"+'、'.join(s)+'，单位均为百分点。\n')
    print("""## 全部比较及不确定性

每个数字为成功率差，括号内是 95% 同时区间，单位为百分点。对 P 分开换网络、第四关节的标准差、其余六个臂关节和夹爪的标准差。对 R 只分网络和八维标准差。每次把被比较组的相应部分换成 W 的值。

| 比较与来源 | 85 千轮 | 86 千轮 | 两点均值 |
|---|---|---|---|""")
    for k,fields in FIELDS.items():
        for f in ('total',*fields):
            print(f'| W−{k} {LABEL[f]} | '+' | '.join(ci(item[f'{k}_{f}_{a}']) for a in (*AGES,'mean'))+' |')
    print(f"""
各因素在不同背景上可能相互影响。每条替换路径上的净变化都恰好等于总差，再平均所有路径。相对 P 和 R 的网络项使用不同的比较对象和替换顺序，不能直接相减。分解解释的是推理时各部分的贡献，不能推断把同样的噪声强行放入训练会怎样。

每个检查点每组 102,400 次，37,530 个初态。按库和任务分层，同一初态的全部结果配对，跨模型和检查点一起重抽 5,000 次。21 项同时区间的临界倍数为 {results['critical']:.5f}。这里只反映已测初态的抽样波动。首点已知后才提出拆分，第二点也来自同一对训练种子。

## 在完全相同的网络上只换第四关节噪声

左边的网络和其余七维噪声固定，单独把第四关节的标准差从 P 换到 W。每格列挽回、丢失和净增成功次数。

| 网络 | 其余七维 | 85 千轮 | 86 千轮 |
|---|---|---|---|""")
    for i in 'pw':
        for j in 'pw':
            q=[results['direct'][f'P_{i}p{j}_{i}w{j}_{a}'] for a in AGES]
            print(f'| {i.upper()} | {j.upper()} | '+' | '.join(f"{x['won']:,} / {x['lost']:,} / {x['won']-x['lost']:+,}" for x in q)+' |')
    print("""
## 模型原本学到的动作标准差

原噪声使用每个模型自己学到的八维标准差。七轴均值只作描述，不能表示对某个关节施加了多少扰动。

| 轮次 | 训练组 | 七轴均值 | 第四关节 | 其余六轴均值 | 夹爪 |
|---|---|---:|---:|---:|---:|""")
    for a in AGES:
        for k in 'pwr':
            key=d['order'][ORDER.index((k*3,a))]
            x=d['native_scales'][key]
            print(f'| {a} 千 | {k.upper()} | {sum(x[:7])/7:.5f} | {x[3]:.5f} | {(sum(x[:7])-x[3])/6:.5f} | {x[7]:.5f} |')
    print("""
## 每一组组合的观察值

每列标的是该部分的来源。固定 9,600 个输入核对，只换标准差时，同一网络输出的动作均值逐位一致。开始仿真后各组按自己的状态继续决策。

| 网络 | 第四关节 | 其余七维 | 85 千轮成功 | 86 千轮成功 |
|---|---|---|---:|---:|""")
    for key in CELLS:
        print('| '+' | '.join(key.upper())+' | '+' | '.join(f'{totals[key,a]:,}' for a in AGES)+' |')
    print("""
## 任务和失败类型

下表是两点平均的等效次数。正的失败变化表示该类失败增加。五项成功数相加再加两类失败的变化等于零，舍入前逐项核对。

| 比较和来源 | 大齿轮 | 16 毫米销 | 12 毫米销 | 圆杆 | RJ45 | 安全失败 | 纯超时 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,fields in FIELDS.items():
        for t in ('total',*fields):
            r=item[f'{k}_{t}_mean']
            parts=r['tasks_by_outcome'][0]+r['total_by_outcome'][1:]
            assert abs(sum(parts))<1.e-6
            print(f'| W−{k} {LABEL[t]} | '+' | '.join(f'{v:+.2f}' for v in parts)+' |')
    print("""
可复算材料为 PICK_NOISE_CN.md、pick_noise_source.py、pick_noise_report.py、pick_noise_stats.py、pickNoiseCheck118all.json 和 pick_noise_note.py。保留原两点主比较及其独立的九项区间。""")


if __name__=='__main__':
    note(Path(sys.argv[1]))
