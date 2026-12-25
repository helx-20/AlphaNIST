"""Reconcile native and scaled gaps with all 20 model-specific measurements."""
from pathlib import Path
import json,sys
import numpy as np
from scale_path_report import CELLS,BASE_CELLS,STAGES,CARDS,PROGRAM,PRIOR,verify,digest,check_series
from scale_path_stats import coefficients,paths,METRICS

GROUP={'split':'双卡分裂减双卡不分裂','batch':'等仿真步数下四卡减双卡（均不分裂）'}
SCALES={'native':'原噪声','small':'六成噪声','change':'六成减原噪声'}
METRIC={'mean':'平均差','slope':'斜率差','shift':'后半段均差减前半段均差'}


def audit(root,d):
    cells=d['cells']
    assert cells=={**CELLS,**BASE_CELLS}
    assert d['stages']==list(STAGES) and d['program']==PROGRAM
    assert d['devices']==CARDS and d['multiplier']==.6 and d['prior']==PRIOR
    assert d['trials']==102400 and d['slots']==37530 and d['machine']=='original'
    prior=root/'doseResult76.json'
    assert digest(prior)==PRIOR
    base=json.loads(prior.read_bytes())
    assert verify(base)==verify(d)
    check_series({**d['training'],**base['training']},cells)
    assert d['combined']=={**base['totals'],**d['totals']}
    for source,sha in d['inputs'].items():
        assert Path(source).name==source and digest(root/source)==sha
    corr=d['analysis']
    assert corr['family']==18 and corr['reps']==5000
    rules=coefficients(cells)
    assert corr['rows'].keys()==rules.keys()
    assert corr['estimable']==sum(row['joint'] is not None for row in corr['rows'].values())
    for k,w in rules.items():
        row=corr['rows'][k]
        assert w==row['coef']
        rate=sum(d['combined'][j]['success']*v for j,v in w.items())/1024
        assert np.isclose(rate,row['value'],rtol=1.e-9,atol=1.e-10)
        if row['joint'] is not None:
            h=row['se']*corr['critical']
            assert np.allclose(row['joint'],[rate-h,rate+h])
    for arm in GROUP:
        for m in METRICS:
            rows=[corr['rows'][f'{arm}_{m}_{s}'] for s in SCALES]
            assert np.isclose(rows[1]['value']-rows[0]['value'],rows[2]['value'])


def show(row):
    if row['joint'] is None:
        return f"{row['value']:+.4f}（标准误为零）"
    l,h=row['joint']
    return f"{row['value']:+.4f} [{l:+.4f}, {h:+.4f}]"


def read(row):
    if row['joint'] is None:
        return '未作判断'
    l,h=row['joint']
    return '同时区间跨零' if l<=0<=h else '同时区间为正' if l>0 else '同时区间为负'


def render(root):
    d=json.loads((root/'scalePathResult76.json').read_bytes())
    audit(root,d)
    c=d['analysis']
    rows=c['rows']
    cells=d['cells']
    t=d['combined']
    print('# 推理噪声是否影响分裂和大批量训练的曲线比较')
    print()
    print('把同一个策略的八个动作标准差都缩到原值的 60%，保留均值和归一化。不同模型各自缩放，动作噪声的绝对大小仍可能不同。')
    print()
    for key,label in GROUP.items():
        s=rows[f'{key}_slope_small']
        z=rows[f'{key}_slope_change']
        print(f"- {label}。六成噪声下，斜率相差每单位 {s['value']:+.4f} 个百分点。调低噪声后，斜率差改变 {z['value']:+.4f} 个百分点，{read(z)}。")
    print()
    print('统一用 262,144,000 个仿真步为一个单位，对应双卡训练 1,000 轮或四卡训练 500 轮。斜率含截距，只用 72 千轮共同起点之后的点。')
    for arm,pairs in paths().items():
        print()
        print('## '+GROUP[arm])
        print()
        print('平均差和前后变化用百分点，斜率差用每单位仿真步数的百分点。括号内为 18 项同时 95% 区间。')
        print()
        print('| 指标 | 原噪声 | 六成噪声 | 六成减原噪声 |')
        print('|---|---:|---:|---:|')
        for m in METRICS:
            print('| '+METRIC[m]+' | '+' | '.join(show(rows[f'{arm}_{m}_{s}']) for s in SCALES)+' |')
        print()
        print('逐点列成功率和净胜局数。每个模型每种噪声评测 102,400 局，两列轮次的单位是千轮。')
        print()
        labels='分裂','不分裂'
        if arm=='batch':
            labels='四卡','双卡'
        a,b=labels
        print(f'| {a} / {b} | 原 {a} | 原 {b} | 净胜局 | 六成 {a} | 六成 {b} | 净胜局 | 变化（局） |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        for u,v in pairs:
            native,small=([t[k]['success'] for k in row] for row in [(cells[u],cells[v]),(u,v)])
            f=lambda x,y:f'{x/1024:.3f}% | {y/1024:.3f}% | {x-y:+d}'
            change=small[0]-small[1]-native[0]+native[1]
            print(f'| {u[-2:]} / {v[-2:]} | {f(*native)} | {f(*small)} | {change:+d} |')
    print()
    print('## 核验和适用范围')
    print()
    print('旧分裂组使用第 32 步起按预测净收益分裂的规则，每次最多 20 个名额。所有模型都保持开熵训练。这里没有使用新版分裂头。四卡对照从 72 千轮起每次更新用双倍数据，等步数时更新次数只有双卡的一半。')
    print()
    print('复核[此前五个端点](DOSE_RESULT_CN.md)，另对 15 个模型用 9,600 个输入检查均值逐位相同、各维标准差等于原值乘 0.6。每组使用固定五库和相同的逐表卡号，动作随机，限幅系数 0.9，时限 15 秒。')
    print()
    print(f"按测试表和任务分层，将同初态槽全部试次共同重抽 5,000 次。两条比较的全部 40 份成绩共享每次抽取，18 项标准化绝对误差最大值的 95% 分位为 {c['critical']:.5f}。判定倍率影响应读最后一列。端点报告保留原来的比较范围。")
    print()
    print('这些结果来自单次训练，复用开发测试库。区间只反映 37,530 个初态槽的抽样波动。补测前已看过原噪声曲线和五个端点，结果仅供探索。')
    print()
    print('[补测方案](SCALE_PATH_CN.md) · [配对数据](scalePathResult76.json) · [统计代码](scale_path_stats.py)')

if __name__=='__main__':
    render(Path(sys.argv[1]))
