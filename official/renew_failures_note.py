"""Separate directly observed copy-only failures from changes elsewhere on each training run."""
from pathlib import Path
import json
import sys
from renew_traffic_note import ORDER,TITLE


def render(folder,n):
    assert n in (36,4000)
    path=f'renewFailures{n}.json'
    x=json.loads((folder/path).read_bytes())
    old=json.loads((folder/f'renewTraffic{n}.json').read_bytes())
    assert x['updates']==old['updates']==n and x['tasks']==old['tasks']
    groups=x['groups']
    for m in ORDER:
        u,v=groups[m],old['groups'][m]
        assert all(u[k]==v[k] for k in v if k not in ('total','by_task'))
        for a,b in zip([u['total'],*u['by_task']],[v['total'],*v['by_task']],strict=True):
            assert all(a[k]==w for k,w in b.items())
            assert a['roots']==sum(a[k] for k in ('no_split_failed','parent_failed','child_failed',
                                                  'twice_failed','split_open_failed'))
            assert a['raw']==a['roots']+a['twice_failed']
            assert a['acted']==a['selected']+a['no_split_failed']+a['no_split_open']+a['no_split_success']
    print(f'# 从 72,000 轮再训 {n:,} 轮，哪些失败只有副本看到了\n')
    if n==36:
        print('这是启动短测，风险模型提前到第 16 和 36 轮更新。以下只检查记账，不能用它判断最终效果。\n')
    print('每个执行过动作的原始开局只算一次。若同一个初态后来再抽到，计作另一次开局。只让已结束并重置的道接收副本，借出的新开局没有执行过动作。\n')
    print('| 选源 | 有失败的开局 | 与不分裂组之差 | 其中未分裂开局之差 | 仅原道失败 | 仅副本失败 | 两路都失败 | 一路已失败、另一路还在跑 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    base=groups['plain']['total']['roots']
    for m in ORDER:
        d=groups[m]['total']
        print(f"| {TITLE[m]} | {d['roots']:,} | {d['roots']-base:+,} | {d['no_split_failed']-base:+,} | {d['parent_failed']:,} | {d['child_failed']:,} | {d['twice_failed']:,} | {d['split_open_failed']:,} |")
    print('\n末四列加上未分裂开局之差，等于总差。只有两路都走完才判断是否仅一路失败。若至少一路还在跑且另一路没有失败，该开局目前没有记入失败数。')
    print('\n“仅副本失败”数出了新观测到的失败。分裂还会让出新开局并改变后续策略和抽样表，不能把这一列解释成相同预算下净增加的失败数。重复失败有助于判定结局的随机性，不能当成两个独立的开局。\n')
    print('## 按任务区分已知结果和未结束的开局\n')
    print('| 选源 | 任务 | 未分裂失败 | 仅原道失败 | 仅副本失败 | 两路都失败 | 两路都成功 | 分裂后未跑完 | 其中一路已失败 | 未分裂且未结束 | 失败开局合计 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in ORDER:
        for t,d in zip(x['tasks'],groups[m]['by_task'],strict=True):
            vals=[d[k] for k in ('no_split_failed','parent_failed','child_failed','twice_failed','both_success',
                                'split_open','split_open_failed','no_split_open','roots')]
            print('| '+TITLE[m]+' | '+t+' | '+' | '.join(f'{w:,}' for w in vals)+' |')
    print('\n为闭合开局总账，本表统计从开始到结束的所有开局。[占用步数和时长预测](RENEW_TRAFFIC'+str(n)+'_CN.md)中的分支结局只取留足 318 步的批次，两表分母不同。')
    print('\n[汇总]('+path+') · [重建与核对](renew_traffic.py) · [终止边界测试](test_renew_traffic.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
