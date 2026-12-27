"""Render the held-out finite policy diagnostic from the locked choices and paired scores."""
from pathlib import Path
import json,sys
from hashlib import sha256

GROUPS=('hold','check')
MEASURES=('p','q')
NAME={'hold':'八卡机','check':'原机','p':'均匀','q':'风险','b2':'B2','b3':'B3','three':'三倍','two':'两倍','zero':'原策略','mass':'权重偏差'}
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆销','RJ45')


def read(folder,file,h):
    raw=(folder/file).read_bytes()
    assert sha256(raw).hexdigest()==h
    return json.loads(raw)


def ci(v):
    if v['direction']=='identical':
        assert v['pp']==v['se']==0.
        return '0（同一策略）'
    a,b=v['joint']
    return f"{v['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def main(folder):
    u=read(folder,'matrixResult92.json','b58fb29b4a26f3b68cffd98b4fd37dd80c0a904d01bb290b02c5c5189b60cc1a')
    sealed=read(folder,'matrixSeal92.json',u['seal'])
    for k in GROUPS:
        read(folder,f'matrix{k.capitalize()}92.json',u['sources'][k])
    assert u['family']==48 and u['active']==44 and u['decision']==dict(mass_ok=True,test_b3=True,direction=False)
    assert sealed['rules']['b3']['lam'] is None and sealed['rules']['b2']['lam']==.32
    print('# 三倍修正通过了训练库换算，重新学习方向没有显示额外收益')
    print()
    g=[u['items'][k+'_p_b3-two']['pp'] for k in GROUPS]
    print(f'在五任务等权、任务内开局均匀的分布上，三倍较两倍的预计成功率分别高 **{g[0]:.3f} 和 {g[1]:.3f} 个百分点**。两台机器上，三倍相对两倍和原策略的同时区间下界均为正，满足[预先登记的五库验证条件](MATRIX_CN.md)。')
    print()
    print('两种上限下都没有看出学习新方向能带来额外改善。B3 经四折选择，直接采用五个相同的三倍单位矩阵。B2 选择了较强的收缩，和固定两倍的差距在两台机器上都跨零。这里证明不了原方向最优。')
    print()
    print('这些是 72,000 轮策略在训练库中用整局概率比换算的估计。每份留出各 524,288 局，遇到安全异常或到 350 步未完成都算失败。两份留出曾用来分析固定方向，属于探索。正式五库有不同的初态和 375 步时限，另按[五库方案](MATRIX_FIVE_CN.md)实测。')
    print()
    print('## 同一局上直接比较')
    print()
    print('每格为成功率差和 95% 同时区间，单位是百分点。均匀开局用 p/q 修正抽样，风险开局用原样本平均。两种都除以完整局数。')
    print()
    for m in MEASURES:
        print(f"### {NAME[m]}开局")
        print()
        print('| 新策略减参照 | 八卡机 | 原机 |')
        print('|---|---:|---:|')
        for t in u['terms'][:8]:
            term=' 减 '.join(NAME[r] for r in t.split('-'))
            print('| '+term+' | '+' | '.join(ci(u['items'][k+'_'+m+'_'+t]) for k in GROUPS)+' |')
        print()
    print('## 三倍相对两倍的分任务贡献')
    print()
    print('分母固定为每份留出的全部开局。每列加总得到整体提升，单位为百分点。没有按分项重新选方向。')
    print()
    print('| 任务 | 八卡机均匀 | 原机均匀 | 八卡机风险 | 原机风险 |')
    print('|---|---:|---:|---:|---:|')
    for j,t in enumerate((*TASKS,'合计')):
        cells=[]
        for l,m in enumerate(MEASURES):
            for k in GROUPS:
                vals=[v[0] for v in u['detail'][k]['contributions'][l]]
                assert abs(sum(vals)-u['items'][k+'_'+m+'_b3-two']['pp'])<1.e-11
                cells.append(f"{(vals[j] if j<5 else sum(vals)):+.4f}")
        print('| '+t+' | '+' | '.join(cells)+' |')
    print()
    print('## 拟合时的取舍')
    print()
    print('固定训练库中另 524,288 局用于四折选择和重拟合。目标是折外加权失败总量，越低越好。选择前代码把失败数写成 14,606，首次载入时即停止。按已核原件的 509,782 次成功更正为 14,506 次失败后，两次拟合得到逐字节一致的参数文件。两份留出在封存后才参与本次比较。')
    print()
    print('| 上限 | 0.005 | 0.02 | 0.08 | 0.32 | 原方向 | 选择 |')
    print('|---|---:|---:|---:|---:|---:|---|')
    for tag,r in sealed['rules'].items():
        print('| '+tag.upper()+' | '+' | '.join(f"{opt['loss']:,.3f}" for opt in r['cv'])+' | '+str(r['lam'] or '原方向')+' |')
    print()
    print('## 概率比和尾部')
    print()
    print('令 r 在均匀开局下为 p/q，在风险开局下为 1。下表列出 100×平均 r(W−1) 的同时区间、平均 rW²、实际权重 rW 的有效样本比例、最大十个失败权重之和占全部失败权重的比例，以及平均的整局标准化平方偏移。W 是原策略替换动作均值后的整局概率比。B3 与三倍逐局相同。')
    print()
    print('| 机器 | 开局 | 策略 | 权重偏差及区间 | 二阶矩 | 有效比例 | 最重十局 | 平方偏移 |')
    print('|---|---|---|---:|---:|---:|---:|---:|')
    for k in GROUPS:
        for m in MEASURES:
            for id in ('zero','two','b2','three'):
                a=u['detail'][k]['diagnostics'][m][id]
                c='0' if id=='zero' else ci(u['items'][k+'_'+m+'_mass-'+id])
                print(f"| {NAME[k]} | {NAME[m]} | {NAME[id]} | {c} | {a['second']:.4f} | {a['ess']:.2%} | {a['worst10']:.2%} | {a['cost']:.4f} |")
    print()
    print(f"每机按 64 个双卡批独立重抽 {u['reps']:,} 次，种子 {u['seed']}。48 项中 B3 减三倍有 4 项逐局恒零，其余 44 项保留重复比较，临界倍数 {u['critical']:.6f}。概率比均值检验的同时区间全覆盖零。与原先 GPU 上计算的两倍参照对齐到同批同卡，改用 CPU 重算对总体成功率换算的绝对影响最大为 {max(abs(v['replay_pp']) for v in u['detail'].values()):.3g} 个百分点。")
    print()
    print('[拟合封存摘要](matrixSeal92.json) · [同时区间](matrixResult92.json) · [八卡机汇总](matrixHold92.json) · [原机汇总](matrixCheck92.json) · [拟合](matrix_fit.py) · [计算](matrix_score.py) · [统计](matrix_stats.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
