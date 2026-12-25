"""Render the conditional calibration report from compact ledgers, without loading a checkpoint."""
import sys
from pathlib import Path
from hashlib import sha256
import json

FILES={'Hold':'af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc',
       'Log':'9852b2ecff90822a35be6d39a301ccb048e37428e737751d20db8915b348af5b',
       'Spread':'afe7fc0fbcb19dedc0c38d7a3527febf63bebf27e2a235dd2b4295fb07ada186'}


def read(base,key):
    data=(base/('refit'+key+'76.json')).read_bytes()
    assert sha256(data).hexdigest()==FILES[key]
    return json.loads(data)


def rows(r):
    for name,desc in [('early','早期'),('expand','扩展')]:
        for a in sorted(r['rank'][name],key=int):
            yield name,a,desc+a,r['rank'][name][a],r['holdout'][name][a]


def main(base):
    h,m,b=[read(base,k) for k in FILES]
    assert h['data']==m['data'] and m['holdout']==b['source']==FILES['Hold']
    assert h['partial']==m['partial']
    q=h['data']
    assert (q['n'],q['valid']['n'],q['train']['n'])==(156754,39245,117509)
    assert b['columns']==['observed','old','new','old_error','new_error']
    print("""# 重新估计分裂收益和时长

在旧版选出的早期名单上，新模型对副本占用步数的估计更接近实测。第 8、16、24 步高估后缀收益的情况也有改善。但在随机抽取的名单上，第 8 步由接近实测变为低估。只凭旧记录，无法判断换模型后同等预算能否节省更多梯度方差。

[预先确定的流程](REFIT_CN.md)将 768 个双卡批次按采集来源各留出最后四分之一。先用 117,509 对拟合，以下统计只用留出的 39,245 对。每个来源在同一次检查中只计一次。最后才用全部 156,754 对重拟合，供独立混合年龄实测。没有训练策略，也没有读取测试库。

## 净收益排名变化

每个单卡批次在完整候选中按预计节省的方差减去每步 89.6405 的代价排序，正值最多取 24 个。下表的“换出”以旧 GPU 名单为基准，CPU 列只换执行设备，其他新版列同时更换模型。“缺标”指新选来源没有双路记录。保留全部同分和缺标，不补位。两个 32 步批次各自采集，分开报告。

| 数据和步数 | 名额 | 旧版入选 | 旧版换 CPU 换出 | 新版入选 | 新版拦下 | 新旧重合 | 新版缺标 | 新版边界并列批 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    switched=missing=0
    for name,age,key,r,t in rows(h):
        x,y,z=[r[v] for v in ('old_gpu','old_cpu','refit_cpu')]
        if name=='early':
            switched+=z['used']-z['overlap']
            missing+=z['missing']
        assert x['cap']==z['used']+z['blocked']
        print(f"| {key} | {x['cap']} | {x['used']} | {x['used']-y['overlap']} | {z['used']} | {z['blocked']} | {z['overlap']} | {z['missing']} | {z['ties']} |")
    print(f"\n早期四个时点换入 {switched:,} 份，其中 {missing:,} 份缺标，占换入量的 {missing/switched:.1%}。下面只在确实有标签且新旧共用的样本上核对预测。")
    for group,title in [('price','旧净收益名单'),('random','随机名单'),('union','全部有标签的来源')]:
        print(f"\n## {title}\n")
        if group=='random':
            print("只有早期采集保留随机名单。扩展名单只覆盖部分高分来源。\n")
        print("""每份按开局权重平方折算后缀收益，时长为两路平均剩余步数。比值为预测总量除以实测总量，1 表示总量相符。净值为折算后的收益减去实际或预计时长的成本。末两列各按自己的预测净值排序，列出最高五分之一减最低五分之一的实测净值均差。

| 数据和步数 | 来源数 | 实测收益 | 旧比值 | 新比值 | 实测步数 | 旧比值 | 新比值 | 实测净值 | 旧预测 | 新预测 | 旧首尾差 | 新首尾差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
        for name,age,key,r,t in rows(h):
            if group not in t:
                continue
            x=t[group]['old_gpu']
            z=t[group]['refit_cpu']
            assert x['n']==z['n']
            a,d,g=x['observed']
            print(f"| {key} | {x['n']} | {a:,.0f} | {x['ratios'][0]:.2f} | {z['ratios'][0]:.2f} | {d:.2f} | {x['ratios'][1]:.2f} | {z['ratios'][1]:.2f} | {g:,.0f} | {x['prediction'][2]:,.0f} | {z['prediction'][2]:,.0f} | {x['spread']:+,.0f} | {z['spread']:+,.0f} |")
    print("""
## 两次第 32 步测量的差异

旧净收益名单中，新版在两批的预测均值相近，实测分别落在预测两侧。以下是看到差异后追加的探索性检查。各年龄内按双卡批次一起重抽 10,000 次，计算净值均值的单项 95% 百分位区间。误差为预测减实测。区间只描述这些批次的波动，不包含重新训练、模型选择或跨行多重比较。

| 数据和步数 | 双卡批次 | 实测净值和区间 | 逐次去一批后的实测范围 | 旧误差和区间 | 新误差和区间 |
|---|---:|---:|---:|---:|---:|""")
    for name,age,key,r,t in rows(h):
        v=b['groups'][name][age]['price']
        def pair(q):
            return f"[{q[0]:,.0f}, {q[1]:,.0f}]"
        def show(j):
            return f"{v['points'][j]:,.0f} {pair(v['interval'][j])}"
        print(f"| {key} | {v['pairs']} | {show(0)} | {pair(v['leave_one'][0])} | {show(3)} | {show(4)} |")
    print("""
两次第 32 步的新版误差区间均含零。按同一时点合并很容易掩盖这种批次差异。早期采集中的第 32 步，去掉一个双卡批次后的实测净值最低约 5,289，完整估计为 7,248。均值对少数批次敏感。独立混龄试验将按完整双卡批次配对，比较整体方差和额外步数的乘积。

[留出汇总](refitHold76.json) · [分批复核](refitSpread76.json) · [全量拟合记录](refitLog76.json) · [计算代码](refit_fit.py)""")


if __name__=='__main__':
    main(Path(sys.argv[1]))
