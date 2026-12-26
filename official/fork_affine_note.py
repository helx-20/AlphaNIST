"""Recompute both fits and the held-out comparison before reporting."""
from pathlib import Path
import json,sys
from control_note import cell
from fork_affine import run,PRIMARY,TESTS,AXES


def load(folder):
    r=json.loads((folder/'controlAffine76.json').read_bytes())
    assert r==run(folder)
    return r


def show(z):
    f=z['fit']
    v=z['scores']
    print('# 按分裂后的方差微调状态校正')
    print()
    if v is None:
        print('**无法可靠区分截距和倍数，不作比较。** 至少一组拟合矩阵的对角线非正，或按对角线缩放后最小特征值不超过最大值的百亿分之一。')
    else:
        verdict='有额外收益' if v['passed'] else '未达到额外收益的判据'
        print(f"**针对分裂后的方差重新校准，{verdict}。** 同样分裂，相对用整局方差校准，原始梯度变化 {cell(v['values'][PRIMARY[0]]['raw'])}。"
              f"相对未微调的原校正，变化 {cell(v['values'][PRIMARY[1]]['raw'])}。")
    print()
    print('初次拟合用 96 个双卡批次，得到只看动作前信息的 278 维校正。把这份校正的输出记为 b。'
          '在接下来 96 批只调两个数，实际减去 a + s × b。P 按不分裂整局方差拟合，Q 按同一名单分裂后的方差拟合。'
          '最后另用 96 批检验。原 28 项比较仍使用完整的后 192 批。')
    print()
    print('|拟合对象|截距 a|倍数 s|对角线缩放后最小与最大特征值之比|')
    print('|---|---:|---:|---:|')
    for j,k in enumerate(('P','Q')):
        a,s=[f"{u:.7g}" for u in f['coef'][k]] if f['coef'] else ('—','—')
        r=f['diagnostics'][j]['ratio']
        ratio='—' if r is None else f'{r:.7g}'
        print(f"|{k}|{a}|{s}|{ratio}|")
    if v is not None:
        print()
        print('拟合批内的差值用直接代入、残差二次型和系数差二次型三种算法核过。该差值只检查实现，不作效果判断。')
        print()
        print('## 后 96 批')
        print()
        ref,opened=z['counts'][-1]
        print(f"独立参照开局 {ref:,} 个，候选开局 {opened:,} 个。N 不校正，B 直接沿用 278 维校正。"
              '尾数 1 表示分裂，0 表示不分裂。差值以各自尺度下十档开局、不分裂、不校正的方差指标为分母，负值为节省。')
        print()
        print('|比较|原始梯度|固定 Adam 分母|')
        print('|---|---:|---:|')
        for k in TESTS:
            name='(Q1−P1)−(Q0−P0)' if k=='interaction' else k.replace('-','−')
            print('|'+name+'|'+'|'.join(cell(v['values'][k][t]) for t in AXES)+'|')
        print()
        print('比较 Q1−P1 和 Q1−B1，两项都要求原始梯度区间上端小于零，固定 Adam 分母区间下端不大于零。'
              'P1−P0 只改变有无分裂。Q1−P0 则两组各自校准。')
        print()
        print(f"两列共 18 项，{v['defined']} 项标准误非零。区间为 10,000 次按双卡批次配对重抽的同时 95% 区间。"
              '拟合系数保持不动，区间不含拟合波动、不同开局间的协方差和重训差异。冻结模型的原始梯度或固定缩放，不代表多轮 PPO 的成功率。')
    print()
    print('[事前约定](FORK_AFFINE_CN.md) · [状态校正主比较](FORK_BASELINE_RESULT_CN.md) · [系数与区间](controlAffine76.json)')


if __name__=='__main__':
    show(load(Path(sys.argv[1])))
