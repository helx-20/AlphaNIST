"""Report a matched-strength sensitivity and separate unstable projections from inferences."""
from pathlib import Path
import numpy as np
import json,sys
from matched_signal import analyze,TAGS

HERE=Path(__file__).resolve().parent
NAMES=dict(sweep='全批梯度',mini='首个小批梯度',update='完整参数增量')


def render(d,name):
    n=TAGS[name]
    assert n==d['tag'] and d['n']==96 and d['draws']==10000
    assert d['family']==18*len(d['pairs'])
    topic={115:'换开局表',116:'按优势挑片段',118:'缩短抽样单位'}[n]
    s=['# '+topic+'，把平均方向调回原有强度后怎样','',
       '各组和参照与主表一致。若只把所有梯度乘以一半，方差会降 75%，但改变的只是强度。这里对每一列候选向量算一个倍率，使其平均向量沿参照平均方向的分量与参照相同。仅作离线比较，训练没有加倍率。','',
       '设 B 是参照平均向量的平方范数，C 是两组均值的内积。两者为正时倍率等于 B/C。设两组方差分别为 U 和 V，其中 V 来自参照。对齐后方差比为 U(B/C)²/V。对齐后误差还包括均值的垂直偏移。表中两个变化均用参照方差作分母。均值项用异批内积，有限样本下垂直偏移平方的估计可略低于零。','',
       '检验时直接比较交叉相乘后的差值，避免对不稳定的倍率套区间。在 '+str(d['family'])+' 项 95% 同时区间内，需先确认 B/V 和 C/V 下端都为正，再判断方差与误差是否同时降低或减半。每个双卡批留一，用 10,000 次高斯乘子，临界值 '+format(d['critical'],'.5f')+'。方向不清不报倍率。未分出表示缺乏足够证据判两项同时下降，不能据此认定相等。','']
    if n==118:
        s+=['R 等概率抽 32 步，W、E、S 按优势分别抽 32、8、1 步。完整更新是进入训练比较的依据。见[原尺度对照](PIECE_RESULT_CN.md)。','']
    for tag,title in NAMES.items():
        s+=['## '+title,'','| 左对右 | 倍率 | 对齐后方差变化 | 对齐后误差变化 | 判读 |','|---|---:|---:|---:|---|']
        for p in d['pairs']:
            a=d['detail'][p+'_'+tag]
            v=' 对 '.join(p)
            if a['direction']:
                m=a['matched']
                decision='两项减半' if a['half'] else '两项下降' if a['gain'] else '未分出'
                s.append(f"| {v} | {m['factor']:.3f} | {100*(m['var']-1):+.2f}% | {100*(m['error']-1):+.2f}% | {decision} |")
            else:
                s.append(f'| {v} | — | — | — | 方向不清 |')
        s.append('')
    s+=['首小批对给定整段等概率抽行，均值与全批相同，方差另含打乱。参数增量指原设置下 20 次更新的总变化，已用两种独立打乱恢复到单次。与参照同向也可能来自两组共享的初始优化器状态。详见[比较方案和推导](MATCHED_SIGNAL_CN.md)、[复算](matched_signal.py)和[逐项区间]('+name+'Signal'+str(n)+'.json)。']
    return '\n'.join(s)


def run(name):
    n=TAGS[name]
    data=json.loads((HERE/f'{name}Signal{n}.json').read_bytes())
    result=analyze(HERE,name)
    for k in data:
        if k not in ('items','critical'):
            assert result[k]==data[k]
    np.testing.assert_allclose(result['critical'],data['critical'],atol=1.e-11)
    assert result['items'].keys()==data['items'].keys()
    for k in result['items']:
        for a,v in result['items'][k].items():
            np.testing.assert_allclose(v,data['items'][k][a],atol=1.e-11)
    return render(data,name)


if __name__=='__main__':
    assert Path(sys.argv[1]).resolve()==HERE and sys.argv[2] in TAGS
    print(run(sys.argv[2]))
