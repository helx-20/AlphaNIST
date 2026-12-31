"""Explain the distinction between absolute output changes and current noise units."""
from pathlib import Path
import json,sys
from state_risk import digest


def row(*v):
    print('| '+' | '.join(map(str,v))+' |')


def section(*v):
    row(*v)
    row(*(['---']*len(v)))


def readings(q):
    for group,label in [('uniform','常规'),('before_safety','安全失败前')]:
        for m in ('R','P'):
            for a in (85,86):
                rec=q['rows'][m+str(a)]
                yield label,m,a,rec,rec['by'][group]


def report(root):
    path=root/'pickBuffers118.json'
    assert digest(path)=='62a02ae2dec667bdd1eaaf7e7712592831c10c0f55974fbfc7df3f021093afe4'
    q=json.loads(path.read_bytes())
    assert q['counts']=={'uniform':9600,'before_safety':901}
    for k,h in q['pins'].items():assert digest(root/f'wpickPoint{k}.json')==h
    u=q['rows']['R86']['by']['uniform']
    v=u['post']['all']
    print('# 按优势挑数据后，观测归一化能解释多少动作变化？')
    print()
    print('在 86 千轮的 9,600 个常规输入上，按优势选片组和随机选片组的平均动作差，'
          f'沿总差方向分解，网络参数占 {v["projection"]["network"]:.2%}，'
          f'观测统计占 {v["projection"]["statistics"]:.2%}，动作噪声占 {v["projection"]["noise"]:.2%}。'
          '这组输入上，动作均值差主要来自网络本身。')
    print()
    print('上一项[逐局互换](PICK_NOISE_RESULT_CN.md)把网络和观测归一化放在一起。这里用固定的训练侧输入把两者拆开。'
          '没有启动新仿真，没有测混合模型的成功率。**表中百分数只能解释动作差，不能用来分摊成功率提升。**')
    print()
    print('## 在相同输入上，把三个变化分别算出来')
    print()
    print('W、R 都从四倍候选池挑出四分之一的 32 步片段，W 按优势挑，R 等概率挑。P 是常规组。'
          '入选概率校正用于损失权重，观测统计按入选行更新。取 9,600 个常规状态，另取 901 个旧策略安全失败前 5 步的状态。'
          '同一批输入用于所有模型，只在内存中互换。')
    print()
    print('从对照模型换到 W，分三步替换策略网络、150 维观测的均值等统计量、八维动作标准差。'
          '前七维用高斯动作经 0.9 限幅后的期望，第八维原样。每项变化取全部六种替换顺序的平均向量。'
          '所有维度先除以 84 千轮相应的动作标准差，再把每一项与总变化的内积除以总变化的平方和。'
          '三项投影相加为 100%，负数表示方向抵消。最后一列比较向量长度，不作加法。')
    print()
    section('输入','W 对','千轮','网络投影','统计投影','噪声投影','统计长度 / 总长度')
    for group,m,a,_,d in readings(q):
        z=d['post']['all']
        v=z['projection']
        assert abs(sum(v.values())-1)<1.e-9
        row(group,m,a,*[f'{v[k]:+.3%}' for k in ('network','statistics','noise')],
            f'{z["rms"]["statistics"]/z["rms"]["total"]:.3%}')
    print()
    print('## 用模型自己的噪声衡量同一变化')
    print()
    rec=q['rows']['R86']
    z=u['focus']
    print('第四关节在 W 组的噪声很小。到 86 千轮，固定 W 网络，只换成 R 的观测统计，常规输入上该关节的动作均值'
          f'均方根差为 {z["rms4"]*rec["sd"][1][3]:.5f}，相当于 W 当时标准差 {rec["sd"][1][3]:.5f} 的 {z["rms4"]:.3f} 倍。'
          '这说明绝对变化小，仍可能相对当前噪声很显眼。')
    print()
    print('在同一网络下互换统计，噪声保持不变。两列倍数分别除以本组第四关节标准差。'
          '限幅前两个同方差高斯策略的 KL 散度等于各维均值差除以各自标准差、平方后求和再除以二。'
          '下表列出 W 网络下该量在全部输入的平均值和第四维所占比例。这里跨模型整套替换统计，与训练中相邻小批测到的 KL 不同。')
    print()
    section('输入','对照','千轮','W 的倍数','对照的倍数','W 平均 KL','第四维占比')
    for group,m,a,_,d in readings(q):
        z=d['focus']
        assert abs(sum(z['per_axis'])-z['avg'])<1e-10
        row(group,m,a,f'{z["rms4"]:.3f}',f'{d["other"]["rms4"]:.3f}',f'{z["avg"]:.5f}',f'{z["per_axis"][3]/z["avg"]:.2%}')
    print()
    print('这组离线输入来自更早的训练策略，没有按当前实际到访频率重新加权。网络在训练中还会适应各自的输入统计。'
          '这里只量出冻结网络在推理时对统计量的直接敏感度，无法排除观测统计通过整个训练过程影响网络。')
    print()
    print('[固定输入与分解](pick_buffers.py) · [恒等式测试](test_pick_buffers.py) · [原始汇总](pickBuffers118.json)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
