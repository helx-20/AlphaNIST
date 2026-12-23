"""Compare raw failures, distinct resets and terminal weight concentration in the pooled runs."""
import hashlib
import json
import math
from pathlib import Path
import sys


NAMES={'poolplain':'固定风险','pooltree':'固定风险＋2% 分裂',
       'flowplain':'更新风险','flowtree':'更新风险＋2% 分裂',
       'histplain':'逐槽历史','histtree':'逐槽历史＋2% 分裂',
       'histlight':'逐槽历史＋0.5% 分裂','flatplain':'均匀 PPO'}
TASKS=['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
TITLES=['大齿轮','16 mm 销','12 mm 销','8 mm 杆','RJ45']
MATCHES=[('poolplain','pooltree'),('flowplain','flowtree'),
         ('histplain','histtree'),('histplain','histlight'),('flatplain','histplain'),
         ('flatplain','poolplain'),('flatplain','flowplain')]
WIDTH=8192


def check(row,split):
    paths,roots=row['paths'],row['roots']
    assert row['safety']+row['timeout']==paths==sum(row['by_path'])
    assert sum(row['by_root'])==roots and sum(row['by_slot'])==row['slots']
    assert sum(row['by_safety'])==row['safety']
    assert len(row['by_path'])==5 and all(0<=a<=b for a,b in zip(row['by_safety'],row['by_path'],strict=True))
    assert all(a>=b>=c>0 for a,b,c in zip(row['by_path'],row['by_root'],row['by_slot'],strict=True))
    counts=row['multiplicity']
    assert roots==sum(counts) and paths==sum((i+1)*v for i,v in enumerate(counts))
    assert len(counts)<=4 and 0<=row['extra']==paths-roots
    assert split or (paths==roots and row['extra']==0)
    for prefix in (['','loss_'] if 'per_10k' in row else ['']):
        a,b=row[prefix+'root_ess'],row[prefix+'path_ess']
        assert 0<a<=b+1.e-5 and a<=roots+1.e-5 and b<=paths+1.e-5
        if not split:
            assert math.isclose(a,b,rel_tol=1.e-9)


def read(folder,m,n):
    f=folder/f'cohort63{n}{m}.json'
    data=json.loads(f.read_bytes())
    a=folder/f'Search{m.capitalize()}S66U{n}.json'
    assert data['source']==hashlib.sha256(a.read_bytes()).hexdigest()
    proof=json.loads(a.read_bytes())
    assert data['method']==m and data['tasks']==TASKS and proof['stem']==a.stem
    assert data['steps']==proof['total']['steps']==32*WIDTH*n
    assert not proof['solver_faults'] and proof['updates']==n
    split=m.endswith(('tree','light'))
    assert proof['arm']==('tree' if split else 'control')
    full=data['full']
    assert full['starts']==proof['total']['completed']+WIDTH
    assert full['paths']==proof['total']['failed'] and full['safety']==proof['total']['safety']
    assert full['roots']==proof['total']['unique_failed_starts']
    windows=data['windows']
    assert len(windows)==(5 if n==5000 else 1)
    bounds=[(0,32*n),*((i*32000,(i+1)*32000) if n==5000 else (0,32*n) for i in range(len(windows)))]
    for (lo,hi),v in zip(bounds,[dict(terminal=full,resolved=data['resolved']),*windows],strict=True):
        t,r=v['terminal'],v['resolved']
        check(t,split)
        check(r,split)
        assert t['first_terminal']==lo and t['last_terminal']==hi-1
        assert r['first_birth']==lo+int(lo>0) and r['last_birth']==hi-350
        assert r['paths']<=t['paths'] and r['roots']<=min(t['roots'],r['starts'])
        for key,rate in t['per_10k'].items():
            assert math.isclose(rate,10000*t[key]/((hi-lo)*WIDTH),rel_tol=1.e-10)
    for k in ('paths','safety','timeout'):
        assert full[k]==sum(w['terminal'][k] for w in windows)
    return data


def render(folder,limit=4,n=5000):
    assert limit in (2,4,8) and n in (36,5000)
    all_data={m:read(folder,m,n) for m in list(NAMES)[:limit]}
    rows={m:d['full'] for m,d in all_data.items()}
    out=['# 固定训练步数下，新增失败来自哪些开局','',
         f'每条训练都使用 {32*n*WIDTH:,} 个仿真步。一次环境重置算一个开局。'
         '同一初态槽可反复开局，同一次开局的多个分支也可分别失败。'
         '把失败路径按开局合并，再按初态槽去重，能看出额外失败有多少来自重复。'
         '这些计数用于解释训练过程，模型选择只看[固定终点的五任务成功率](REPLICATION_CN.md)。','',
         '## 每万仿真步','',
         '| 方法 | 失败路径 | 有失败的开局 | 重复失败路径 | 失败开局 ESS | PPO 终止行按开局合并的 ESS |',
         '|---|---:|---:|---:|---:|---:|']
    for m,v in rows.items():
        d=v['per_10k']
        out.append(f'| {NAMES[m]} | {d["paths"]:.3f} | {d["roots"]:.3f} | {d["paths"]-d["roots"]:.3f} | '
                   f'{d["root_ess"]:.3f} | {d["loss_root_ess"]:.3f} |')
    out+=['',r'先把同一开局下所有失败分支的终止权重相加，记为 $w_i$。权重有效样本量 '
          r'$\mathrm{ESS}=(\sum_i w_i)^2/\sum_i w_i^2$。前一列采用开局 $p/q$ 乘以分支权重，'
          '最后一列采用 PPO 损失中归一化后的终止行权重。两列只衡量权重集中程度，'
          '未计入开局间相关性或其他时间步的梯度。PPO 使用全部训练行，未用额外的随机抽取次数筛行。','',
          '## 全程总量','',
          '| 方法 | 开局 | 安全失败 | 纯超时 | 失败路径 | 有失败的开局 | 有失败的初态槽 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for m,v in rows.items():
        out.append('| '+NAMES[m]+' | '+' | '.join(f'{v[k]:,}' for k in
                   ['starts','safety','timeout','paths','roots','slots'])+' |')
    out+=['','### 逐组变化','',
          '| 方法 | 对照 | 开局 | 失败路径 | 有失败的开局 | 重复失败路径 | 有失败的初态槽 | 失败开局 ESS |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for a,b in MATCHES:
        if a not in rows or b not in rows:
            continue
        orig,alt=rows[a],rows[b]
        out.append(f'| {NAMES[b]} | {NAMES[a]} | '+' | '.join(f'{alt[k]/orig[k]-1:+.2%}'
                   if orig[k] else f'+{alt[k]:,} 条' for k in
                   ['starts','paths','roots','extra','slots','root_ess'])+' |')
    out+=['','当对照中没有重复失败时，表中直接列新增路径数。'
          '分裂后，部分低风险路径会提前让位，未形成失败结局。路径和开局的计数应分开看。','',
          '### 各任务有失败的开局数','',
          '| 方法 | '+' | '.join(TITLES)+' |','|---|---:|---:|---:|---:|---:|']
    for m,v in rows.items():
        out.append('| '+NAMES[m]+' | '+' | '.join(f'{x:,}' for x in v['by_root'])+' |')
    if n==5000:
        out+=['','## 各训练阶段每万步对应的失败开局数','',
              '按失败终止时刻分段。若同一开局的失败分支跨越边界，两段各计一次，全程只计一次。'
              '前四段熵系数为 0.006，最后一段为零。每段另留有按开局时间统计的原表，'
              '去掉段首沿用旧表的开局和结尾未留足 350 步的开局。','',
              '| 方法 | 54–55 千轮 | 55–56 千轮 | 56–57 千轮 | 57–58 千轮 | 58–59 千轮 |',
              '|---|---:|---:|---:|---:|---:|']
        for m,v in all_data.items():
            out.append('| '+NAMES[m]+' | '+' | '.join(f'{w["terminal"]["per_10k"]["roots"]:.3f}'
                       for w in v['windows'])+' |')
    out+=['','[逐开局核验](global_cohorts.py) · [制表脚本](global_diversity.py)','',
          ' · '.join(f'[{NAMES[m]}](cohort63{n}{m}.json)' for m in rows)]
    return '\n'.join(out)


if __name__=='__main__':
    assert len(sys.argv) in (3,4)
    print(render(Path(sys.argv[1]),*map(int,sys.argv[2:])))
