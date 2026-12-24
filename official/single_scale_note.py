"""Put conditional net savings in units of the whole raw two-rank gradient variance."""
from hashlib import sha256
from pathlib import Path
import json
import sys


def render(root):
    d=json.loads((root/'singleScale76.json').read_bytes())
    path=root/'single76formal.json'
    assert sha256(path.read_bytes()).hexdigest()==d['base']
    src=json.loads(path.read_bytes())
    r=d['result']
    assert d['policy']==src['policy'] and r['count']==len(d['raw'])==64
    assert abs(r['second']-r['signal']-r['variance'])<1.e-6
    print('# 一次分裂能省下整批梯度方差的多少\n')
    print('**这里只把一次分裂决策的局部净收益换成整批方差的百分比。** 分子截止在原局首次终止与 32 步采样段末两者中较早的时刻。分母用不分裂时完整 32 步的原始策略梯度和。正数代表节省，负数代表增加。\n')
    print('| 规则 | 每双卡批次平均节省 | 相对整批方差 | 近似 95% 区间 | 分别删一批后的范围 |')
    print('|---|---:|---:|---:|---:|')
    for k,title in [('current','原排序，二分和四分混合'),('weighted','加权排序，只二分')]:
        a=r['methods'][k]
        assert abs(src['marginal'][k]['all']['all']['net']-a['saved'])<1.e-6
        q=a['saved']/r['variance']
        assert abs(a['fraction']-q)<1.e-12
        l,h=a['interval']
        print(f"| {title} | {a['saved']:+,.0f} | {q:+.3%} | [{l:+.3%}, {h:+.3%}] | [{a['min_delete']:+.3%}, {a['max_delete']:+.3%}] |")
    print('\n## 分母怎样量\n')
    print('冻结同一份 72,000 轮策略，保持同一开局分布和重要性校正。每批两卡各 4,096 道，先走 352 步，再记满 32 步。对每个样本用开局权重乘未经标准化的广义优势估计，再乘动作对数概率的梯度。双卡先累加成一条向量，再计算批次之间的样本方差迹。分子和分母都用梯度和，都不含熵项、价值损失和优化器更新。\n')
    print(r'对每个双卡批次的向量 $Z_i$，方差迹估计为 $\sum_i\|Z_i-\bar Z\|^2/(n-1)$。')
    print(f"实测二阶矩 {r['second']:,.0f}，不同批次间交叉内积均值 {r['signal']:,.0f}，相减得 **{r['variance']:,.0f}**。按时点分层删一批的标准误为 {r['variance_se']:,.0f}。\n")
    print('64 批按分裂时点分成四层，每层 16 批。128 次单卡初始化逐项核对首批开局、首帧和动作随机状态。模拟器后续路径可以不同。在每层分别删除一整批双卡记录，保持分子四个时点等权，分母重新计算方差迹。对比值使用分层刀切法标准误及正态近似区间。区间只用于判断数量级，未校正多项比较。\n')
    print('**不能把这个比例乘四。** 一段里多次分裂会改变之后能选的来源、被替换的轨迹及未结束的分支数量。分子也未包括新局、跨段占道、整批优势标准化和后续 PPO 更新。[整局成本](CYCLE_RESULT_CN.md)与[连续训练斜率](RENEW_DESIGN_CN.md)分别回答这两个问题。\n')
    print('[单次收益和成本](SINGLE_RESULT_CN.md) · [汇总](singleScale76.json) · [复算](single_scale.py) · [验证](test_single_scale.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
