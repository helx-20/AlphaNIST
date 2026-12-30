"""Cross-check the twelve simultaneous intervals and render the fixed-scale supplement."""
from pathlib import Path
import sys,json
from hashlib import sha256
import numpy as np

END=(86,88,90)
LABEL={'W':'按优势选片段','R':'等概率选片段','P':'常规训练','A':'动态重开'}
T=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def read(base):
    a=json.loads((base/'pickScaledAll118.json').read_bytes())
    for k,h in a['inputs'].items():
        assert sha256((base/k).read_bytes()).hexdigest()==h
    assert (a['draws'],a['seed'],a['family'],a['trials'],a['slots'])==(5000,118906,12,102400,37530)
    assert set(a['success'])==set(a['groups'])=={c+str(i) for c in LABEL for i in END}
    y=np.asarray(a['counts'])
    assert y.shape==(3,5,12) and np.all(y.sum(0)==20480)
    names=[f'pickScaledPoint{i}.json' for i in END]
    assert set(names).issubset(a['inputs'])
    panels={}
    for i,name in zip(END,names,strict=True):
        r=json.loads((base/name).read_bytes())
        assert r['scale']==.6 and r['at']==i*1000
        panels[i]=r
        for c in LABEL:
            k=c+str(i)
            j=a['groups'].index(k)
            o=r['totals'][r['codes'][c]]
            assert a['success'][k]==o['success']==sum(o['by_task'])==y[0,:,j].sum()
            for b,key in enumerate(('by_task','safety','timeout')):
                assert o[key]==y[b,:,j].tolist()
            if c!='W':
                b=r['comparisons']['W_'+c]['clean']
                assert b['net']==b['increases']-b['decreases']==a['success']['W'+str(i)]-o['success']
    for k,v in a['items'].items():
        x,b,c=k.split('_')
        assert x=='W'
        m,n=('W'+b,'W'+c) if b.isdigit() else ('W'+c,b+c)
        assert abs(a['success'][m]-a['success'][n]-v['pp']*1024)<1.e-7
        if v['joint'] is not None:
            np.testing.assert_allclose(v['joint'],v['pp']+np.array([-1.,1.])*a['critical']*v['se'],rtol=0,atol=1.e-12)
    return a,panels


def ci(v):
    return '无可估波动' if v['joint'] is None else f"[{v['joint'][0]:+.4f}, {v['joint'][1]:+.4f}]"


def decide(v):
    return {'positive':'前者高','negative':'前者低','undefined':'无法估计','unresolved':'未分出'}[v['direction']]


def note(base):
    a,p=read(base)
    h=a['success']
    item=a['items']
    last=item['W_90_86']
    print(f"""# 相同六成推理噪声比例下，四倍采集后如何选片段

第 90 千轮，按优势组成功 {h['W90']:,}/102,400，成功率 {h['W90']/1024:.4f}%。比同样采四倍再等概率抽片段多成功 {h['W90']-h['R90']:+,} 次。两组成功率差的同时区间为 {ci(item['W_R_90'])} 个百分点。按优势组从 86 到 90 千轮变化 {last['pp']:+.4f} 个百分点，区间 {ci(last)}。

四组都保留各自网络、观测归一化和训练得到的动作标准差。仅在评测副本把八维动作标准差乘 0.6。相同比例下，各组实际噪声仍可能不同。这份补充比较不替代原噪声主检验或噪声互换试验。

## 五库结果

W 和 R 每次都采 128 步，从中选取 32 步片段。W 优先选择优势偏离全池平均较大的片段，按入选概率校正。R 等概率选择。P 按原方式采集。A 多抽有成有败的起点，并根据历史结果选择回退位置。P 和 A 每次采 32 步。

| 轮次（千） | 方案 | 成功率 | 成功 | 安全失败 | 纯超时 | 总失败 |
|---:|---|---:|---:|---:|---:|---:|""")
    for i in END:
        for c in LABEL:
            r=p[i]['totals'][p[i]['codes'][c]]
            s=h[c+str(i)]
            print(f"| {i} | {c} {LABEL[c]} | {s/1024:.4f}% | {s:,} | {sum(r['safety']):,} | {sum(r['timeout']):,} | {102400-s:,} |")
    print("""
## 同轮配对

挽回指对照失败、W 成功，丢失指对照成功、W 失败。两者相减等于净多成功次数。同轮九项和跨轮三项共用一套同时区间。

| 轮次（千） | 组间差 | 挽回 | 丢失 | 净多成功 | 成功率差（百分点） | 95% 同时区间 | 判断 |
|---:|---|---:|---:|---:|---:|---|---|""")
    for i in END:
        for c in 'RPA':
            r=p[i]['comparisons']['W_'+c]['clean']
            v=item[f'W_{c}_{i}']
            print(f"| {i} | W 减 {c} | {r['increases']} | {r['decreases']} | {r['net']:+} | {v['pp']:+.4f} | {ci(v)} | {decide(v)} |")
    print("""
## 按优势组继续训练的变化

| 较后减较前（千轮） | 净多成功 | 成功率差（百分点） | 95% 同时区间 | 判断 |
|---|---:|---:|---|---|""")
    for i,j in ((88,86),(90,88),(90,86)):
        v=item[f'W_{i}_{j}']
        print(f"| {i} 减 {j} | {h['W'+str(i)]-h['W'+str(j)]:+} | {v['pp']:+.4f} | {ci(v)} | {decide(v)} |")
    print("""
## 同样采集量下的分任务净成功差

各任务 20,480 次。只列 W 减 R 的次数，帮助判断合计变化来自哪里。

| 轮次（千） | """+' | '.join(T)+' | 合计 |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for i in END:
        r=p[i]['comparisons']['W_R']['clean']
        print(f"| {i} | "+' | '.join(f'{x:+}' for x in [*r['by_task'],r['net']])+' |')
    hit=[x for x,s in h.items() if 102400-s<=102]
    verdict='达到 102 次以下或等于 102 次失败的组别为 '+'、'.join(hit)+'，仍须独立新库确认。' if hit else '没有一组达到至多 102 次失败，对应这批试次中 99.9% 的要求。'
    print(f"""
{verdict}

按库和任务分层，37,530 个初态各自携带全部重复试次、方案与轮次，同步重抽 5,000 次。十二项的最大标准化偏差临界倍数为 {a['critical']:.5f}。区间只反映评测初态抽样波动。单次训练和仿真重跑的差异未由该区间覆盖。""")


if __name__=='__main__':
    note(Path(sys.argv[1]))
