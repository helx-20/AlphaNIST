"""Per-stage cash flows in simulator steps and failure labels from immutable training receipts."""
import json,sys
from pathlib import Path
import numpy as np
from renew_traffic import digest
from leg_metrics import GROUPS,check,check_results
from renew_binary import finish

DRAWS=2*4096*32*4000
TITLES={'plain':'不分裂','price':'净收益分裂'}


def load(root,f):
    return json.loads((root/(f+'.json')).read_bytes())


def verify(root):
    first=dict(traffic=load(root,'priceTraffic4000'),binary=load(root,'priceBinary4000'),
               gate=load(root,'renewGate4000'),time=load(root,'priceTime76'))
    last=load(root,'legMetrics4000')
    assert last['updates']==4000
    meta=load(root,'legVerifypriceu4000r2')
    for name,stem in GROUPS.items():
        a,b=[load(root,stem+'S'+u+'U4000') for u in ('74','76')]
        check(a,b,name,4000)
        if name=='price':
            assert meta['models']==b['refresh']
            assert b['model']['sha']=='1a3febc30dffbf8222459e04e82cedc4447460d13481881e30db2c535ae98120'
        assert last['starts'][name]['proof']==digest(root/(a['stem']+'.json'))
        for stage,r in ((first,a),(last,b)):
            row=stage['traffic']['groups'][name]
            assert stage['binary']['margin']==350
            assert row['receipt']==digest(root/(r['stem']+'.json'))
            assert stage['time'][name]['model']==r['model']
            stats=row['total']
            agg=r['total']
            assert stats['raw']==agg['failed'] and stats['roots']==agg['unique_failed_starts']
            assert stats['safety']==agg['safety'] and stats['total_steps']==agg['steps']==DRAWS
            assert stats['raw']==stats['roots']+stats['extra']
            f=stage['binary']['groups'][name]['all']
            assert f['split']<=stats['selected'] and f['roots']<=stats['acted']
            assert f['opposite']+f['both']<=f['split']
            clean={k:v for k,v in f.items() if k not in ('plain','normalized','overhead','min_saved')}
            derived=finish(clean)
            for k in ('plain','normalized'):
                for metric,val in derived[k].items():
                    np.testing.assert_allclose(f[k][metric],val,rtol=1.e-10,atol=1.e-13)
            np.testing.assert_allclose(f['min_saved'],derived['min_saved'])
    for item in (first,last):
        check_results(item,4000)
        g=item['gate']['groups']['price']['total']
        assert g['nominal']==g['chosen']+g['vetoes']+g['limited_by_age_or_history']+g['limited_by_space']
        t=item['traffic']['groups']['price']['total']
        assert t['steps']==g['same_steps']+g['cross_steps']
    assert first['traffic']['tasks']==last['traffic']['tasks']
    return first,last


def rows(first,last):
    return (('72–76',first),('76–80',last))


def render(first,last):
    print('# 净收益分裂在两段训练中用掉多少步')
    print()
    print('两条曲线从同一份 72,000 轮策略出发，在第 76,000 轮分别从各自模型和风险表重启。全程开熵，沿用二值奖励，分裂后两条路径各保留一半权重。每组每段 1,048,576,000 个仿真步。')
    print()
    print('## 可用名额与实际成本')
    print()
    print('| 千轮 | 每次至多 20 份的总额 | 年龄或已选限制 | 空道不足 | 非正分拦截 | 实际分裂 | 每份步数 | 总占用 | 跨采样段的步数占副本步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label,d in rows(first,last):
        g=d['gate']['groups']['price']['total']
        fields=' | '.join(f'{g[k]:,}' for k in ('nominal','limited_by_age_or_history','limited_by_space','vetoes','chosen'))
        print(f"| {label} | {fields} | {g['steps']/g['chosen']:.2f} | {g['steps']/DRAWS:.3%} | {g['cross_steps']/g['steps']:.2%} |")
    print()
    print('每份步数为实际副本道步数，训练结束仍未结束的局只计已走部分。每 32 步更新一次策略，跨段步数只计跨出分裂所在段的部分。')
    print()
    print('## 新开局、失败来源与用时')
    print()
    print('| 千轮 | 方式 | 实际开局次数 | 失败路径 | 至少一路失败的开局 | 同一开局新增失败 | 每万步失败路径 | 安全失败 | 训练小时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for label,d in rows(first,last):
        for name in GROUPS:
            t=d['traffic']['groups'][name]['total']
            elapsed=max(d['time'][name]['training'])
            print(f"| {label} | {TITLES[name]} | {t['acted']:,} | {t['raw']:,} | {t['roots']:,} | {t['extra']:,} | {t['raw']*10000/DRAWS:.3f} | {t['safety']:,} | {elapsed/3600:.3f} |")
    print()
    print('开局按实际执行了动作的原始重置计数，同槽再次重置另计，借走的空道和副本不另算。每次只分两路，因此额外失败数就是两路都失败的开局数。用时取两进程各自训练计时的较大值，不含测试。')
    print()
    print('## 只看成败标签能省多少方差')
    print()
    print('| 千轮 | 分裂开局 | 一成一败 | 两路都失败 | 两路都成功 | 加权方差节省 | 步数持平所需 | 计成本后变化 | 自归一化后变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label,d in rows(first,last):
        t=d['binary']['groups']['price']['all']
        print(f"| {label} | {t['split']:,} | {t['opposite']:,} | {t['both']:,} | {t['split']-t['opposite']-t['both']:,} | {t['plain']['saved']:.4%} | {t['min_saved']:.4%} | {t['plain']['cost_adjusted']:+.4%} | {t['normalized']['cost_adjusted']:+.4%} |")
    print()
    print('这一表只保留距段末至少 350 步出生的原始开局，保证两路都有完整结局。两路随机取一与两路各半权相比，只有一成一败时，单局会额外引入 $w^2/4$ 的方差。用两路剩余步数的平均值计副本成本。负变化表示计入成本后仍节省方差。按开局数归一的加权估计和按总权重归一的估计分别报告。')
    print()
    print('成败相同时，动作与优势仍可能不同。表中节省量只针对这批轨迹的加权失败率。策略梯度还涉及动作、优势和归一化，最终效果须看[五库成功率及斜率](PRICE_EXTEND_CN.md)。')
    print()
    print('## 后一段各任务收到的副本')
    print()
    print('| 任务 | 份数 | 占全部副本 | 每份步数 | 失败开局数 | 不分裂的失败开局数 |')
    print('|---|---:|---:|---:|---:|---:|')
    t=last['traffic']
    p,b=[t['groups'][k] for k in ('price','plain')]
    for task,u,v in zip(t['tasks'],p['by_task'],b['by_task'],strict=True):
        n=u['selected']
        cost=f"{u['steps']/n:.2f}" if n else '—'
        print(f"| {task} | {n:,} | {n/p['total']['selected']:.2%} | {cost} | {u['roots']:,} | {v['roots']:,} |")
    print()
    print('各任务实际抽到的次数可不同。两条曲线各自刷新初态风险表，后段差异也受此前策略和开局分布影响。')
    print()
    print('[前段训练记录](RenewPriceS74U4000.json) · [后段训练记录](RenewPriceS76U4000.json) · [后段分项](legMetrics4000.json) · [风险表复核](legVerifypriceu4000r2.json) · [计算程序](leg_metrics.py)')


if __name__=='__main__':
    render(*verify(Path(sys.argv[1])))
