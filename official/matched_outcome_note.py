"""Render the exact crossovers in both orders and a separate same-device comparison."""
import sys,json
from pathlib import Path

LEAD=dict(official=('官方','官方'),plain=('重采样','重采样'),
          m77op=('官方','重采样'),m77po=('重采样','官方'),
          m77os=('官方','小噪声'),m77ps=('重采样','小噪声'))
NAMES=dict(native='两份原模型的总差',noise_at_official='官方网络下换噪声',
           network_at_plain='重采样噪声下换网络',network_at_official='官方噪声下换网络',
           noise_at_plain='重采样网络下换噪声',interaction='两种网络下的噪声效应之差',
           network_at_small='同卡小噪声下换网络',change_at_small='小噪声下的差距减原始差距',
           official_to_small='官方从原噪声换成小噪声',plain_to_small='重采样从原噪声换成小噪声')


def note(d,file):
    assert d['slots']==37530 and d['trials']==102400 and d['bootstrap']==5000
    y=d['counts']
    effects=d['parts']
    print('# 开熵 69,000 轮，两组互换动作标准差\n')
    def net(k):
        return effects[k]['clean']['net']
    print(f"不分裂重采样比官方在同一批测试中多成功 {net('native'):,} 局。只比较两份网络，统一用官方噪声时差 {net('network_at_official'):+,} 局，统一用重采样噪声时差 {net('network_at_plain'):+,} 局。")
    if d['small']:
        print(f"另换成同一份更小的标准差，同卡对照相差 {net('network_at_small'):+,} 局。")
    print('正数表示重采样网络多成功。网络包含均值参数和观测归一化统计。\n')
    print('## 六格实测\n' if d['small'] else '## 四格实测\n')
    print('| 网络 | 噪声来源 | 五任务等权成功率 | 成功 | 安全失败 | 纯超时 | 百步内成功 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k in ['official','m77op','m77po','plain']+(['m77os','m77ps'] if d['small'] else []):
        a,b=LEAD[k]
        r=y[k]
        print(f"| {a} | {b} | {r['clean']/1024:.3f}% | {r['clean']:,} | {r['safety']:,} | {r['timeout']:,} | {r['by100']:,} |")
    print('\n## 按两种顺序拆开原始差距\n')
    print('前四项的方向都是从官方换成重采样。前两行相加与接着的两行相加，都等于原始差距。最后一行是固定重采样网络换噪声所得的差，减去固定官方网络换噪声所得的差。值为零时，测得的噪声效应不随网络改变。\n')
    def table(keys):
        print('| 对比 | 净增成功 | 成功率差与 95% 区间（百分点） | 安全失败增减 | 纯超时增减 | 百步内成功增减 |')
        print('|---|---:|---:|---:|---:|---:|')
        for k in keys:
            z=effects[k]
            m=z['clean']['macro']
            lo,hi=m['interval']
            print(f"| {NAMES[k]} | {net(k):+,} | {m['pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {z['safety']['net']:+,} | {z['timeout']['net']:+,} | {z['by100']['net']:+,} |")
        print()
    table(['noise_at_official','network_at_plain','network_at_official','noise_at_plain','native','interaction'])
    if d['small']:
        print('## 同一份小噪声\n')
        print('这两份另外的冻结对照使用不分裂组 59,000 轮关熵后的八个标准差，前七维平均为 0.3389。两份沿用相同的分卡顺序。把重采样的原成绩与它的小噪声成绩比较时，后四张表的卡号不同。\n')
        table(['network_at_small','change_at_small','official_to_small','plain_to_small'])
    extra=json.loads((Path(sys.argv[1])/'match77sensitivity.json').read_bytes())
    assert extra['tasks']==effects['interaction']['clean']['by_task']
    assert extra['total']==net('interaction')
    def ci(n):
        lo,hi=extra['intervals'][str(n)]['interaction']['interval']
        return f'[{lo:+.4f}, {hi:+.4f}]'
    print(f"**两种替换顺序的交互项接近零界限。** 上方第一张差值表中，交互项的区间下限对重抽次数敏感。固定数据和随机种子，改为 20,000 次时为 {ci(20000)}，100,000 次时为 {ci(100000)} 个百分点。不能据此判断哪个网络对噪声更敏感。两种同噪声条件下的网络差在三次复算中均为正，单项区间均不跨零。[敏感性复核](match77sensitivity.json) · [代码](matched_bootstrap.py)\n")
    print('## 分任务的同噪声成功局数差\n')
    print('| 噪声 | 大齿轮 | 16 毫米插销 | 12 毫米插销 | 8 毫米插杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,name in [('official','官方'),('plain','重采样'),('small','小噪声')]:
        key='network_at_'+k
        if key in effects:
            print('| '+name+' | '+' | '.join(f'{i:+d}' for i in effects[key]['clean']['by_task'])+' |')
    print('\n每格用相同五库 102,400 局，按库和任务分层，对 37,530 个不同初态槽配对重抽 5,000 次。区间为逐项区间，只反映本批测试槽的差异，不包括重训、重跑和换卡的影响。原四格的同网络换噪声全在原卡，跨网络的后四张表使用不同卡。区间跨零时不能确认有差异。\n')
    print('这里只替换执行时的八维标准差，先采样再对前七维限幅。构建替换模型时按参数逐项检查，另用 2 个 CPU 线程从同一批 9,600 个输入复核动作均值和标准差。复算探针摘要时沿用相同线程数。没有改动训练、网络或正式主线的成绩。不同噪声下离成功率上限的距离不同，不能把差距的缩小直接归因于噪声。\n')
    print(f'[汇总与逐项区间]({file}) · [参数与分卡](MATCHED_SCALES_CN.md) · [复算](matched_outcomes.py) · [单测](test_matched_outcomes.py)')


if __name__=='__main__':
    name=sys.argv[2]
    assert name in ('match77factorial.json','match77full.json')
    note(json.loads((Path(sys.argv[1])/name).read_bytes()),name)
