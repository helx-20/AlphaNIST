"""Render a separately registered update prediction diagnostic from the two sets of paired pools."""
from pathlib import Path
from hashlib import sha256
import json,sys


def note(root,label):
    i={'law':115,'pick':116}[label]
    name=label+'Link'+str(i)+'.json'
    gram=label+'Transfer'+str(i)+'.json'
    v=json.loads((root/name).read_bytes())
    assert v['input']==sha256((root/gram).read_bytes()).hexdigest()
    assert v['n']==96 and v['family']==3*len(v['methods']) and v['seed']==i*10000+1097
    def show(k):
        j=v['items'][k]
        return f"{j['point']*100:.2f} [{j['lo']*100:.2f}, {j['hi']*100:.2f}]"
    print('## 同批梯度能解释多少最终更新的波动')
    print()
    print('用另外 95 批估计平均位移和一个非负倍率，预测留出批完整的参数增量。每批只更换一次留出对象。'
          '同一批里两个实际排列都对着同一个预测计分。与只用其余批平均增量相比，预测的平方误差降低多少，就算能解释多少。负值表示预测更差。')
    print()
    print('两种预测都用整段的负梯度。第二种逐坐标除以起点 Adam 二阶矩的平方根加 ε。'
          '前两列单位是百分比，差值是第二列减第一列，单位为百分点。')
    print()
    print('|组|原始梯度解释比例|固定分母后解释比例|两列之差|')
    print('|---|---:|---:|---:|')
    for m in v['methods']:
        print('|'+m+'|'+'|'.join(show(m+'_'+k) for k in ('raw','scaled','change'))+'|')
    print()
    print('以 P 为参照，下面同列比较各组的方差变化。只做描述。P 为对应检验里的原抽样组。')
    print()
    print('|组|原始梯度方差变化|固定分母后的方差变化|参数增量方差变化|')
    print('|---|---:|---:|---:|')
    ref=v['detail']['P']
    for m in v['methods'][1:]:
        d=v['detail'][m]
        entries=[d[k][j]/ref[k][j]-1 for k,j in [('raw','variance'),('scaled','variance'),('raw','update')]]
        print('|'+m+'|'+'|'.join(f'{x:+.3%}' for x in entries)+'|')
    print()
    print(f"这些是独立于主表的补充比较。每次删去一个双卡批再完整重做拟合，{v['family']} 项共用 10,000 次高斯乘子，"
          f"95% 同时区间临界倍数为 {v['critical']:.5f}。只看一个倍率的线性预测，不能代表全部非线性关系。"
          f"可复核[方案](UPDATE_TRANSFER_CN.md)、[向量内积]({gram})、[拟合倍率和完整区间]({name})和[留出计算](update_link_stats.py)。")


if __name__=='__main__':
    note(Path(sys.argv[1]),sys.argv[2])
