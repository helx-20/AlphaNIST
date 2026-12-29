"""Exact necessary counts on a fixed five-bank panel. CPU, no policy selection."""
import hashlib
import json
from pathlib import Path
import sys

LABELS='success contact_1 contact_2_5 contact_6_8 contact_9_32 contact_33_plus other_safety timeout'.split()
TASKS='gear_mesh_large peg_insert_16mm peg_insert_12mm rod_insert_8mm rj45'.split()
ZH=['大齿轮','16 毫米销','12 毫米销','圆杆','RJ45']
TOTAL=102400
LIMIT=TOTAL//1000


def allocation(early,mid,late,other):
    assert all(type(z) is int and z>=0 for z in (early,mid,late,other))
    contact=early+mid+late
    all_fail=contact+other
    assert all_fail<=TOTAL
    need=max(0,all_fail-LIMIT)
    assert max(0,need-contact)==max(0,other-LIMIT)
    return dict(all_fail=all_fail,contact=contact,other=other,need=need,
                after_early=max(0,need-early),after_mid=max(0,need-early-mid),
                gap=max(0,need-contact),room=LIMIT-other,
                late_need=max(0,late-(LIMIT-other)) if other<=LIMIT else None)


def totals(rows):
    assert len(rows)==8 and all(len(r)==5 for r in rows)
    assert all(type(x) is int and x>=0 for r in rows for x in r)
    assert [sum(t) for t in zip(*rows,strict=True)]==[20480]*5
    ok,b,c,d,e,f,g,h=map(sum,rows)
    result=allocation(b+c+d,e,f,g+h)
    assert result['all_fail']==TOTAL-ok
    return result


def read(root,age):
    assert age in (96,100)
    path=root/f'hundredPhase{age}.json'
    data=json.loads(path.read_bytes())
    assert data['end']==age and data['ages']==list(range(88,age+1,4))
    assert data['tasks']==TASKS and data['labels']==LABELS
    for f,v in data['refs'].items():
        assert Path(f).name==f and hashlib.sha256((root/f).read_bytes()).hexdigest()==v
    for g in ('native','scaled'):
        c=data['groups'][g]['counts']
        for k in data['ages']:
            for m in ('M','P','MR'):
                totals(c[str(k)][m])
    return data


def render(data):
    print('# 距离 99.9% 还要解决哪些失败？\n')
    print('每点 102,400 次，最多失败 102 次。把失败转为成功记为救回。'
          '原失败数为 F，救回 R 次，原成功转为失败 L 次，则新失败数恰为 F−R+L。'
          '因此必须救回至少 F−102+L 次。超力转为越界或超时不计作救回。\n')
    print('以六成噪声下第 96 千轮为例，重开组有 423 次失败。若其他失败全保留且没有新增失败，'
          '必须救回 329 次超力中的 321 次。即使前 32 步超力全部解决，仍要救回此后 162 次中的 154 次。'
          '若又新增 9 次失败，单靠修复这 329 次就不够。\n')
    ref=data['groups']['scaled']['counts']['96']['MR']
    assert totals(ref)==allocation(96,71,162,94)
    print('## 各轮需要救回多少次\n')
    print('P 为原库，M 为历史成败加份，MR 在 M 上增加安全失败前八步重开。'
          '后三列分别假设将指定时段的所有超力都转为成功，其他结局不变，列出距目标还需救回多少次。'
          '三列都从原始结果单独计算。\n')
    print('|噪声|千轮|组|原失败|需救回|超力|其他失败|解决 1–8 步后|解决 1–32 步后|解决全部超力后|')
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for g,label in [('native','原'),('scaled','六成')]:
        c=data['groups'][g]['counts']
        for k in data['ages']:
            for m in ('P','M','MR'):
                r=totals(c[str(k)][m])
                print(f'|{label}|{k}|{m}|'+''.join(str(r[key])+'|' for key in
                      ('all_fail','need','contact','other','after_early','after_mid','gap')))
    print('\n## 重开组第 33 步起的超力\n')
    print('每格列出该任务至少需救回的次数 / 已有次数。假设其余超力全部解决、其他失败全部保留、没有新增失败。'
          '所有任务共享剩余额度，每一列分别把余量全给该任务，单列下限不能相加代替合计。'
          '若其他失败已超过 102 次，单修超力不可达，用横线表示。\n')
    print('|噪声|千轮|余量|'+'|'.join(ZH)+'|合计|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for g,label in [('native','原'),('scaled','六成')]:
        for k in data['ages']:
            rows=data['groups'][g]['counts'][str(k)]['MR']
            room=totals(rows)['room']
            def cell(n):
                return f'{max(0,n-room)}/{n}' if room>=0 else f'—/{n}'
            print(f'|{label}|{k}|{room:+d}|'+''.join(cell(x)+'|' for x in rows[5]+[sum(rows[5])]))
    print('\n这些是对固定试次的必要条件。其他类别也能改善时应重新代入救回数，'
          '上述分类下限不再适用。这里没有预测某种训练方法能改善多少，也没有据此调整训练样本。'
          f'[原始计数](hundredPhase{data["end"]}.json) · [分时段比较](HUNDRED_PHASE_{data["end"]}_CN.md)')


if __name__=='__main__':
    render(read(Path(sys.argv[1]),int(sys.argv[2])))
