"""Summarize the contribution of each training-only initial state tag."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
from moment_origin import TAGS,PROOF


def show(k,t,prior):
    a,b=t['total'],t['low']
    assert (a['draws'],a['unique'])==(prior['n'],prior['distinct'])
    assert b['draws']==prior['influence']['bins'][0]['n']
    for group,table in [(a,'tag'),(b,'low_by_tag')]:
        for key in ('length','targets','factors','cost','slots','unique','steps','budget','draws'):
            np.testing.assert_allclose(np.sum([r[key] for r in t[table]],0),group[key],atol=1.e-10,rtol=1.e-10)
    print('## '+('建表批' if k=='fit' else '首次留出批')+'\n')
    print(f"最低档共 {b['slots']:,} 个槽。这里观察到该档 {b['draws']:,} 个开局，平均 {b['steps']/b['draws']:.3f} 步，"
          f"其中 {sum(b['length'][:2]):,} 个在前 5 步内结束。按现行概率和新概率换算的该档步数占比分别为 "
          f"{b['steps']/a['steps']:.3%} 和 {b['factors'][3][0]/a['factors'][3][0]:.3%}。"
          f"这一档使整体平均局长改变 {b['cost']:+.4f} 步。\n")
    print('以下只看最低档。标签来自初态库，时长来自自然重置。\n')
    print('| 初始标签 | 槽数 | 开局数 | 1 步 | 2–5 步 | 6–8 步 | 9–32 步 | 33–128 步 | 129–350 步 | 平均步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for tag,r in zip(TAGS,t['low_by_tag'],strict=True):
        avg=f"{r['steps']/r['draws']:.2f}" if r['draws'] else '—'
        print(f"| {tag} | {r['slots']:,} | {r['draws']:,} | "+' | '.join(f'{x:,}' for x in r['length'])+' | '+avg+' |')
    print('\n下面按初始标签拆**所有档位**的新平减现行。每一列相加等于合计，保留位数会产生舍入差。成本项体现局长变化，单局项体现校正后的梯度二阶矩变化，单位为现行指标的百分比。\n')
    print('| 标签 | 现行份额 | 新平份额 | 局长贡献（步） | 原始成本项 | 原始单局项 | 原始合计 | 固定分母合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for tag,r in zip([*TAGS,'合计'],[*t['tag'],a],strict=True):
        x=r['targets']
        ((c,ca),(v,va))=r['budget']
        print(f"| {tag} | {x[0]:.2%} | {x[3]:.2%} | {r['cost']:+.4f} | {c:+.3%} | {v:+.3%} | {c+v:+.3%} | {ca+va:+.3%} |")
    if k=='review':
        comp=prior['comparison']['differences']['fitted_minus_current']
        np.testing.assert_allclose(np.sum(a['budget'],axis=0),[comp[h]['relative'] for h in ['raw','adam']],atol=1.e-12)
    print()


def run(base):
    f=base/'moment76review.json'
    assert sha256(f.read_bytes()).hexdigest()==PROOF
    d=json.loads((base/'momentOrigin76.json').read_bytes())
    prior=json.loads(f.read_bytes())
    assert tuple(d['tags'])==TAGS and d['proof']==PROOF
    print('# 最低风险一档的短局来自哪里\n')
    r=d['data']['review']
    for k in ('slots','draws'):
        assert r['low_by_tag'][1][k]>r['low'][k]*.5
    print('首次留出批中，最低风险档的开局有 '
          f"{r['low_by_tag'][1]['draws']/r['low']['draws']:.2%} 标为 start_assembled（从已装配状态开始）。"
          '这解释了短局集中在哪类初态。换表后最短一档的步数份额仍很小。\n')
    print('这是看到[换表结果](PROPOSAL_MOMENT_RESULT_CN.md)后的描述性拆分。只读[按重置标签汇总的开局和成本](momentOrigin76.json)，'
          '不按标签分配名额。标签反映初始状态，不能由标签或局长判断终局成败。\n')
    for key,t in d['data'].items():
        show(key,t,prior['data'][key])
    a=r['tag'][2]
    b=r['tag'][1]
    print(f"按全部档位合计，平均局长变化 {r['total']['cost']:+.3f} 步，其中 start_near_assembled 贡献 {a['cost']:+.3f} 步，"
          f"start_assembled 贡献 {b['cost']:+.3f} 步。接近装配和已装配两类初态在这里的作用不同。\n")
    print('## 分解方法\n')
    print(r'记现行及新平的方差成本为 $C_0 V_0$、$C_1 V_1$，其中 $C$ 是平均局长，$V$ 是每局中心校正后的二阶矩。'
          r'两者之差恒等于 $(C_1-C_0)(V_1+V_0)/2 + (V_1-V_0)(C_1+C_0)/2$。'
          '每个差值都按初始标签分摊，用全部参照开局数作分母。这样两项对称地分摊交互量，不依赖先替换哪一项。'
          '标签份额由全库槽概率精确相加，局长和梯度项由原表留存轨迹换算。分项不作独立推断。')


if __name__=='__main__':
    run(Path(sys.argv[1]))
