"""Explain the two controlled noise levels without replacing main fixed-suite results."""
from pathlib import Path
import json,sys
from state_risk import digest
from plateau_compare import PROOF,A,B,C,D,PAIRS,identities,contrasts

LABELS={'small':'同一小噪声，84 减 68','large':'同一大噪声，84 减 68','small_minus_large':'小噪声增量减大噪声增量',
        'early_swap':'68 的网络，大噪声换为小噪声','late_swap':'84 的网络，大噪声换为小噪声',
        'late_network':'小噪声固定，85 的网络减 84','early_equal_large':'68 的网络，原噪声换为 84 的噪声',
        'open':'开熵原值，84 减 68','end':'收尾原值，85 减 69','finish_change':'两次收尾的增量差',
        'early_finish':'69 减 68','late_finish':'85 减 84'}


def show(folder):
    z=json.loads((folder/'plateauFull85.json').read_bytes())
    plan=json.loads((folder/'plateauNoise85.json').read_bytes())
    assert PROOF==digest(folder/'plateauNoise85.json')
    assert all(digest(folder/k)==v for k,v in z['inputs'].items())
    assert plan['n']==9600 and z['gpu']==[0,0,1,0,1] and z['slots']==37530 and z['draws']==5000
    rows=z['contrasts']
    assert {k:r['coefficients'] for k,r in rows.items()}==contrasts(True)
    identities(rows)
    small,large,delta=[rows[k]['clean'] for k in ('small','large','small_minus_large')]
    def bounds(v):
        def endpoint(p):
            return f"{p:+.6f}" if 0 < abs(p) < .0005 else f"{p:+.3f}"
        return '['+', '.join(endpoint(p) for p in v)+']'
    print('# 两份开熵模型在同一动作噪声下的表现')
    print()
    print(f"以第 68,000 轮为参照，第 84,000 轮在相同小噪声下的成功数变化为 **{small['net']:+,} 局**，相同大噪声下为 **{large['net']:+,} 局**。两者相差 {delta['net']:+,} 局，合 {delta['pp']:+.3f} 个百分点，同时 95% 区间 {bounds(delta['joint'])}。")
    print()
    if delta['joint'][0]<=0<=delta['joint'][1]:
        print('这组测试未能区分两档噪声下的提升幅度。单独一档的区间跨零，也不能证明两份模型等效。')
    else:
        which='小' if delta['pp']>0 else '大'
        print(f"同一{which}噪声下的成功率增量更大。这个差异包括成功率接近满分时剩余可改善空间的变化。")
    print()
    print('## 七种组合')
    print()
    print('每格五任务等权测 102,400 局。第 84,000 轮的大噪声和第 85,000 轮的小噪声均取训练所得八维标准差原值。表中网络含观测归一化，轮次单位为千轮。')
    print()
    print('|网络|标准差来源|七个关节标准差均值|成功率|成功|安全失败|纯超时|100 步内成功|')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    x,y,h=PAIRS
    for name,a,b in [(A,68,68),(h,68,84),(C,84,84),(x,68,85),(y,84,85),(B,69,69),(D,85,85)]:
        c=z['counts'][name]
        assert c['clean']==z['totals'][name]['success']
        std=plan['probe'][str(b)]['std']
        if name in PAIRS:
            assert plan['probe'][name]['std']==std and plan['probe'][name]['mean']==plan['probe'][str(a)]['mean']
        print(f"|{a}|{b}|{sum(std[:7])/7:.5f}|{c['clean']/1024:.3f}%|{c['clean']:,}|{c['safety']:,}|{c['timeout']:,}|{c['by100']:,}|")
    print()
    print('## 配对比较')
    print()
    print('差值均为后者相对起点的变化，局数列保留实际符号。五项成功率等权，各列均用相同的 37,530 个初态槽共同重抽 5,000 次。所有成功率差的同时区间覆盖下表 12 项。')
    print()
    print('|比较|成功变化|百分点|单项 95% 区间|同时 95% 区间|安全失败|纯超时|100 步内成功|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for key,name in LABELS.items():
        r=rows[key]
        t=r['clean']
        print(f"|{name}|{t['net']:+d}|{t['pp']:+.3f}|{bounds(t['single'])}|{bounds(t['joint'])}|{r['safety']['net']:+d}|{r['timeout']['net']:+d}|{r['by100']['net']:+d}|")
    print()
    limit=rows['late_network']['clean']['joint'][1]
    if abs(limit)<.0005:
        print(f"固定第 85,000 轮的小噪声，换上收尾后的网络和观测归一化时，同时区间上端为 {limit:+.6f} 个百分点，极接近零。只观察了一条训练路径，还不能判断这一差异能否稳定重现。")
        print()
    print('## 各任务成功局数的变化')
    print()
    print('|比较|大齿轮|16 mm 插销|12 mm 插销|8 mm 插杆|RJ45|')
    print('|---|---:|---:|---:|---:|---:|')
    for key,name in LABELS.items():
        print('|'+name+'|'+'|'.join(f'{n:+d}' for n in rows[key]['clean']['by_task'])+'|')
    print()
    print('## 范围与限制')
    print()
    print('相同五库、相同卡序、15 秒、随机动作、前七维按 0.9 限幅。新增三格在 9,600 个存档输入上核过动作均值未变。两次独立关熵收尾分别从第 68,000 和 84,000 轮的开熵模型出发。第 69,000 轮使用自己的标准差，不能把它与第 85,000 轮的差解释为固定噪声下的网络差。')
    print()
    print('只用一条训练路径，区间描述同一批模型在测试场景上的变化，未覆盖重训波动。所有替换只用于分析，不参与正式成绩或主图。')
    print()
    print('[方案](PLATEAU_NOISE_CN.md) · [原始收尾对照](PLATEAU_OUTCOME_CN.md) · [逐项结果](plateauFull85.json) · [模型核对](plateauNoise85.json) · [配对分析](plateau_compare.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]))
