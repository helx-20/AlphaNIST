"""Observed occupied steps, not nominal quotas or complete-case means."""
import json
from hashlib import sha256
from pathlib import Path
import sys

ORDER=('plain','duration','head')
TITLE=dict(plain='不分裂',duration='时长校正',head='学习打分')
PREFIX=dict(plain='SearchGrowplain',duration='RenewDuration',head='RenewHead')


def render(root,n):
    data='renewTraffic'+str(n)+'.json'
    x=json.loads((root/data).read_bytes())
    assert x['updates']==n and n in (36,4000)
    groups=x['groups']
    assert x['complete_margin']==318
    print(f'# 从 72,000 轮重启后 {n:,} 轮的副本开销和开局数\n')
    print('以下是训练采样记录。每组双卡、每卡 4,096 道、每次更新 32 步，每组共 '+f"{n*32*8192:,} 个仿真步。三组恢复同一份策略和抽样表，熵系数为 0.006。")
    if n==36:
        print('36 轮仅用于短测，两次风险更新被提前到第 16、36 轮。短测不进入正式训练，也不用于判定成功率。')
    print('\n## 相同步数下多收集了什么\n')
    print('| 规则 | 实际开局 | 复制次数 | 副本占用步数 | 占比 | 段外步数 | 失败路径 | 按开局去重 | 重复失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in ORDER:
        z=groups[m]
        t=z['total']
        b=(root/f'{PREFIX[m]}S74U{n}.json').read_bytes()
        assert sha256(b).hexdigest()==z['receipt']
        assert t['raw']==t['roots']+t['extra'] and t['total_steps']==n*32*8192
        assert t['raw']==sum(a['raw'] for a in z['by_task'])
        print(f"| {TITLE[m]} | {t['acted']:,} | {t['selected']:,} | {t['steps']:,} | {t['steps']/t['total_steps']:.3%} | {t['cross_steps']:,} | {t['raw']:,} | {t['roots']:,} | {t['extra']:,} |")
    print('\n开局以实际执行第一步计。已抽到但借给其他来源的重置和末尾未执行的重置另计。一次开局分成两路、两路都失败时算两条失败路径，按开局去重只计一次。重复抽到同一初态槽的不同开局仍分别计数。训练期间策略和分布都在变，不能把失败总量的组间差都归因于分裂。\n')
    print('## 计入跨越 32 步采样段的开销\n')
    print('| 规则 | 跨段副本 | 跨段步数占副本步数 | 结束时仍在跑 | 留足时间的副本 | 预测剩余步数 | 实测副本步数 | 实测原道步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in ORDER[1:]:
        t=groups[m]['total']
        q=t['early']
        assert q>0 and t['steps']>0 and t['selected']>=q
        print(f"| {TITLE[m]} | {t['past']:,} | {t['cross_steps']/t['steps']:.2%} | {t['censored']:,} | {q:,} | {t['predicted']/q:.2f} | {t['time_copy']/q:.2f} | {t['time_source']/q:.2f} |")
    print('\n占道从副本执行第一步开始，计到它第一次终止的那一步，末尾仍未终止的只记已走步数。跨段步数只算离开首次分裂所在采样段后的部分。预测和实测均值取距收集结束至少 318 步的全部来源，因最小分裂年龄 32 步、最长一局 350 步，该批次不会漏掉长后缀。\n')
    print('## 分裂后两路的实际结果\n')
    print('| 规则 | 都失败 | 仅原道失败 | 仅副本失败 | 都成功 | 一成一败占比 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ORDER[1:]:
        t=groups[m]['total']
        fields=('both_failed','source_only','copy_only','neither')
        assert sum(t[f] for f in fields)==t['early']
        print('| '+TITLE[m]+' | '+' | '.join(f"{t[f]:,}" for f in fields)+f" | {(t['source_only']+t['copy_only'])/t['early']:.2%} |")
    print('\n同样只取留足 318 步的来源。一成一败只是终局标签的差异。即使终局标签相同，动作、耗时和梯度也可能不同。\n')
    print('## 按实际来源任务拆分\n')
    print('| 规则 | 任务 | 执行开局 | 分裂来源 | 占全部分裂 | 副本步数 | 占本任务步数 | 失败路径 | 失败开局 | 相比不分裂多出的失败开局 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in ORDER:
        z=groups[m]
        for i,(task,r) in enumerate(zip(x['tasks'],z['by_task'],strict=True)):
            frac=f"{r['selected']/z['total']['selected']:.2%}" if m!='plain' else '—'
            delta=r['roots']-groups['plain']['by_task'][i]['roots']
            print(f"| {TITLE[m]} | {task} | {r['acted']:,} | {r['selected']:,} | {frac} | {r['steps']:,} | {r['steps']/r['total_steps']:.2%} | {r['raw']:,} | {r['roots']:,} | {delta:+,} |")
    print('\n[训练设计](RENEW_DESIGN_CN.md) · [汇总]('+data+') · [复算](renew_traffic.py) · [边界验证](test_renew_traffic.py) · [打分重放](renew_panel.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
