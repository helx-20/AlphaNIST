"""Describe the scope and uncertainty of the exploratory raw-gradient decomposition."""
import json,sys
from pathlib import Path
from hashlib import sha256


def show(path):
    z=json.loads((path/'wholeTerms76.json').read_bytes())
    assert sha256((path/'whole76formal.json').read_bytes()).hexdigest()==z['source']
    assert z['family']==18 and z['reps']==10000 and z['seed']==765813
    names={'duration':'时长校正','head':'学习打分','weighted':'加权失败方差'}
    def cell(t):
        a,b=t['joint']
        return f"{100*t['value']:+.4f}% [{100*a:+.4f}%, {100*b:+.4f}%]"
    print('# 分裂首步与其余梯度的交叉项')
    print()
    print('三组的交叉项变化区间都跨零。加权失败方差组选源时，首步自身的方差有可辨的下降，整批方差的变化仍不确定。当前证据不支持把两路首步互减用于续训。')
    print()
    print('这是对[整批检验](WHOLE_RESULT_CN.md)的事后分析，仍用同一批第 72,000 轮冻结梯度。每组两个卡组各 64 批，使用未标准化的优势。令 T=F+R 为整批原梯度，F 为本段新分裂两路的首步贡献，R 为其余梯度。只把两路的首步优势互换，得到相应的首步梯度 H。V 与 C 分别表示方差矩阵和交叉协方差矩阵的迹。')
    print()
    print('## 固定互减系数 0.5')
    print()
    print('互减后为 T−H/2。首步自身变化为 V(H)/4−C(F,H)，交叉项变化为 −C(R,H)，两者相加得到整批变化。下表统一除以 V(T)。')
    print()
    print('|选源|首步占比|首步自身变化|交叉项变化|整批变化|')
    print('|---|---:|---:|---:|---:|')
    for k,n in names.items():
        a=z['arms'][k]
        print('|'+n+'|'+'|'.join(cell(a[x]) for x in ['first','first_change','rest_covariance_change','raw_change'])+'|')
    print()
    print('单独观察首步时，改用 V(F) 作分母。首步占比小不能限定整批效应的大小，交叉项也会改变。')
    print()
    print('|选源|相对首步自身的方差变化|相对整批方差在 β=0 处的导数|同批拟合 β|同批拟合后的整批方差变化|')
    print('|---|---:|---:|---:|---:|')
    for k,n in names.items():
        a=z['arms'][k]
        fit=a['in_sample']
        print(f"|{n}|{cell(a['relative_first_change'])}|{cell(a['at_zero_slope'])}|{fit['beta']:.4f}|{100*fit['change']:+.5f}%|")
    print()
    print('## 选择系数能改善多少')
    print()
    print('按 V(T−βH) = V(T) + β²V(H) − 2βC(T,H)，非负系数的样本内最优值为 max(0,C(T,H)/V(H))。同批既用于拟合又用于计算，未计均值偏移和重新标准化。最后两列只说明在这批未标准化梯度上能拟合出多大变化，没有给新批次的收益保证。')
    print()
    print(f"以上 18 项区间按卡组内的双卡整批配对重抽 10,000 次，对每项除以自身的重抽标准误，取最大绝对偏差的 95% 分位数 {z['critical']:.3f}。重抽沿用整批检验的种子，但这些区间单独成组，不能替换原有的 45 项主分析。")
    print()
    print('此前[单次选源的首步分析](SIBLING_CN.md)使用各年龄独立名单，每卡最多 24 对，先按年龄计算再平均。这里连续运行，重置后新局加入同一段，按卡组分层统计。两次都用未标准化优势，候选状态和聚合方式不同，不能把旧首步变化直接代入整批。')
    print()
    print('[分项汇总](wholeTerms76.json) · [复算程序](whole_terms.py) · [直接向量测试](test_whole_terms.py) · [数值复核](WHOLE_PRECISION_CN.md) · [单步 Adam](ADAM_RESULT_CN.md)')


if __name__=='__main__':
    show(Path(sys.argv[1]))
