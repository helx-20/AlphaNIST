"""Publish each direct contrast on its declared scale, separated from paired transport."""
from hashlib import sha256
from pathlib import Path
import json
import sys

from fixed_gate import validate,direction

NAMES={'current':'本轮风险表','uniform':'全库均匀','ten':'十档','slot':'逐槽'}
WORDS={'pass':'通过','unresolved':'未分出','reverse':'明确反向'}


def ci(v):
    lo,hi=v['joint']
    x=v['value'] if 'value' in v else v['relative']
    return f'{x:+.3%} [{lo:+.3%}, {hi:+.3%}]'


def describe(decision):
    method=NAMES.get(decision['selected'])
    if decision['train']:
        assert method is not None and decision['stop'] is None
        return f'**按登记顺序选中{method}表，进入一对同表训练。** 每次最多分裂 40 份，对照为零份。是否提高成功率、是否加快提升都要等实训。'
    reason={'ten':'十档换表未过第一关','split':f'在选定的{method}表内，加分裂没有通过判据',
            'transfer':f'{method}表在 80 千轮触发迁移否决'}[decision['stop']]
    return f'**不启动新的固定表训练。** {reason}。按登记顺序到此停止，不用别的表或分裂名额替代。'


def render(folder):
    def get(name):
        return json.loads((folder/name).read_bytes())
    decision=get('fixedGate80.json')
    assert decision==validate(folder)
    assert sha256((folder/'FIXED_SPLIT_CN.md').read_bytes()).hexdigest()==decision['plan']
    t=get('proposal76formal.json')['stats']['rows']
    b=get('cut80formal.json')['stats']
    p=b['paired']['rows']
    d=b['direct']['rows']
    g=get('fixedShift80.json')
    f=g['stats']['rows']
    selected=decision['selected']
    status=decision['evidence']
    out=['# 固定开局表的选择与迁移复核','',describe(decision),'',
         '仅用冻结模型的梯度方差和仿真步数作决定，未按策略成功率选表。负值代表在相同仿真预算下节省方差。两列是原始策略梯度，以及按固定 Adam 分母缩放的梯度。方括号标注各组的 95% 同时区间。','',
         '## 72 千轮选表','',
         '配对换算时，同一批开局按实际与目标概率之比重新计成本。单独用十档实采反算原表的那一行和各项直接差，统一以原风险表不分裂的实测成本为分母。其余配对差各以同批换算的比较对象为分母。','',
         '| 比较 | 同时项数 | 原始梯度 | 固定 Adam 分母 | 判读 |','|---|---:|---:|---:|---|']
    def row(label,n,x,k):
        flag=direction(x)
        if k in status:
            assert status[k]==flag
        note=WORDS[flag] if k in status else '未用于判定'
        return f"| {label} | {n} | {ci(x['raw'])} | {ci(x['adam'])} | {note} |"
    for v in [
        ('十档减原表，十档批反算',24,t['reverse'],'ten_paired'),
        ('十档减原表，独立实采',24,t['none'],'ten_direct'),
        ('逐槽减十档，十档批换算',12,p['ten']['deciles'],'slot_on_ten'),
        ('逐槽减十档，逐槽批换算',12,p['slot']['deciles'],'slot_on_slot'),
        ('逐槽减原表，逐槽批换算',12,p['slot']['original'],'slot_vs_original'),
        ('逐槽减十档，独立实采',32,d['vs_ten_0'],'direct_ten'),
        ('逐槽减原表，独立实采',32,d['vs_risk_0'],'direct_risk')]:
        out.append(row(*v))
    if selected is not None:
        label=NAMES[selected]+'表内，32 份减不分裂'
        out.append(row(label,24,t['within32'],'within') if selected=='ten' else row(label,32,d['within_32'],'within'))
    out+=['','“通过”要求原始列上端小于零且固定分母列下端不大于零。“明确反向”要求原始列下端大于零且固定分母列上端不小于零。独立实采的换表差和下面的迁移差只在明确反向时否决。未分出不能解释为相同。','',
          '## 80 千轮否决检查','',
          f"80 千轮不分裂主线的 288 个独立双卡批，参照道共 {g['n']:,} 个开局、{g['distinct']:,} 个初态槽。固定 72 千轮的两张候选表，用 80 千轮的策略和参照道换算。各项以 80 千轮对应比较对象的成本为分母，共八项。",'',
          '| 比较 | 同时项数 | 原始梯度 | 固定 Adam 分母 | 判读 |','|---|---:|---:|---:|---|']
    for law in ('ten','slot'):
        for ref in ('current','uniform'):
            key=ref+'80' if law==selected else ''
            out.append(row(NAMES[law]+'减'+NAMES[ref],8,f[law][ref],key))
    out+=['','| 目标表 | 平均概率比 | 全库最大比 | 实测最大比 | 反向最大比 | 有效开局数 |','|---|---:|---:|---:|---:|---:|']
    for law,diag in g['diagnostics'].items():
        out.append(f"| {NAMES[law]} | {diag['mass']:.5f} | {diag['max_ratio']:.3f} | {diag['observed_max']:.3f} | {diag['inverse_max']:.3f} | {diag['effective']:,.1f} |")
    out+=['','概率比是目标表概率除以实际抽样概率。有效开局数用概率比之和的平方除以平方和。三段各重抽 96 个双卡批，共 10,000 次。各项复用相同批次，按最大标准化偏差给出区间。这里只检验旧主线的第 80 千轮，无法代替在新表上续训后的实测。','',
          '[登记方案](FIXED_SPLIT_CN.md) · [判据和来源](fixedGate80.json) · [80 千轮汇总](fixedShift80.json) · [换算](fixed_shift.py) · [决定](fixed_gate.py)']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(Path(sys.argv[1])))
