"""Render a rolling diagnostic. Matches are defined by the initial panel, never by later failures."""
from pathlib import Path
import sys,json,hashlib
import numpy as np

AGES=(104,108,112,116)
NAMES={'P':'原库','DR':'固定提前八步','A':'按上次成败调整'}
SIZES=[23,13,6,2,352,102004]
LIMIT=102400//1000
LABELS=('下落后越界','手腕起点敏感','圆杆先下落再超力','接头先下落再超力')
TOTAL=sum(SIZES)


def checked(d,age):
    assert d['types']==['edge','sensitive','rod','plug','other','old_success']
    assert list(map(len,d['ids']))==SIZES[:4] and len(set(sum(d['ids'],[])))==44
    assert all(1<=i<=396 for i in sum(d['ids'],[]))
    assert len(d['history'])==67 and len(d['current'])==14
    assert d['controls'][6]==d['original']
    assert set(d['current'])==set(d['controls']+d['full'])
    assert set(d['future'])==set(d['ages'])=={str(t) for t in AGES if t<=age}
    assert not (set(d['history']) & set(d['current']))
    for past in [d['history'],d['current'],*d['future'].values()]:
        for t,r in past.items():
            m=np.array(r['table'])
            assert m.dtype.kind in 'iu' and m.shape==(6,5) and (m>=0).all() and m.sum(1).tolist()==SIZES
            assert r['clue_lift']==m[:4,0].sum() and r['other_lift']==m[4,0] and r['new']==m[5,1:].sum()
            assert r['fail']==m[:,1:].sum()==396-r['clue_lift']-r['other_lift']+r['new']
            assert r['nonclue']==m[4:,1:].sum()==r['fail']-44+r['clue_lift']
    for group in d['future'].values():
        assert set(group)==set(NAMES)
    old=d['current'][d['original']]
    assert old['fail']==396 and old['new']==old['other_lift']==old['clue_lift']==0
    return d


def read(root,age):
    assert age in AGES
    prev=None
    for a in AGES:
        if a>age:
            break
        d=checked(json.loads((root/f'causeCohort120x{a}.json').read_bytes()),a)
        for k,h in d['ages'].items():
            assert h==hashlib.sha256((root/f'roadCases{k}.json').read_bytes()).hexdigest()
        if prev is not None:
            for k,v in prev.items():
                if k in ('ages','future'):
                    assert all(d[k][x]==j for x,j in v.items())
                else:
                    assert d[k]==v
        prev=d
    return prev


def render(d,age):
    prev=np.sum([r['table'] for r in d['history'].values()],axis=0)
    curr=np.sum([r['table'] for r in d['current'].values()],axis=0)
    assert prev[:4,0].tolist()==[0,0,10,55] and curr[:4,0].tolist()==[0,0,0,24]
    assert prev[2,1]==392
    assert [v['table'][3][0] for v in (d['current'][k] for k in d['controls']+d['full'])]==[2]*6+[0]+[2]*6+[0]
    assert not any(any(row[:2]) for row in prev[:1])
    rows=d['future']
    a=rows[str(age)]['A']
    assert 102<=LIMIT<103 and TOTAL==102400
    print('# 把有复查线索的 44 次失败单列后，还有多远能到 99.9%')
    print()
    print('十万轮按上次成败调整重开时点，推理噪声取六成。五库 102,400 次里有 396 次失败。逐例核对发现，12 个初态上的 44 次失败有明确的复位或接触线索。**就算把这 44 次全部变成成功，又不引入一次新失败，也只到 99.65625%。要到 99.9%，还得再少 250 次失败。**')
    print()
    print('这里把分母固定。达到目标最多允许 102 次失败。真实的复位改动可能影响其他试次，以上只是算术假设。正式成绩不变，保留所有初态。')
    print()
    print('## 同一起点在其他模型上能成功吗')
    print()
    print('先固定十万轮原评测中的试次。每个试次在其他评测中只找同库、同初态、同一道的那一条。下表是成功次数除以对应记录数。最后一列是动态重开组从 104 千轮起每四千轮一次的六成噪声记录。')
    print()
    print('|复查线索|初态数|原失败数|十万轮前|十万轮各组|续训至 '+str(age)+' 千轮|')
    print('|---|---:|---:|---:|---:|---:|')
    for i,text in enumerate(LABELS):
        n=SIZES[i]
        done=sum(r['A']['table'][i][0] for r in rows.values())
        print(f'|{text}|{[7,3,1,1][i]}|{n}|{prev[i,0]}/{67*n:,}|{curr[i,0]}/{14*n:,}|{done}/{len(rows)*n}|')
    print()
    print('前两类在早期和十万轮这 81 套记录里都没成功过。手腕敏感的三处又都能在很小的初始位置调整后装好。圆杆和接头在移开手臂后也会超力，但同一起点曾经成功。特别是接头，十万轮七组各两档噪声共 28 条中有 24 次成功，只有动态重开组两档都失败。**一个起点有可疑接触，也可能存在可行的动作。**')
    print()
    print('十万轮前的 67 套为 84 千轮两套、85 至 99 千轮每点四套、92 千轮另五套六成噪声。十万轮 14 套含原评测。各套共用初态，训练历史、随机数或模型可能重叠。这些次数用来找成功先例，不能当成独立试验估计成功概率。')
    print()
    print('## 续训后失败总数相近，失败的是同一批吗')
    print()
    print('每行都和同一份原评测对齐。先列 44 次和其余 352 次中仍失败多少，再加上原来成功、这次失败的数量，得到该行全部失败。最后一列假设只把原 44 次中仍失败的部分全部修好，其他结果照旧。')
    print()
    print('|千轮|模型|原 44 次仍败|原 352 次仍败|新增失败|全部失败|假设修好后仍败|')
    print('|---:|---|---:|---:|---:|---:|---:|')
    print('|100|按上次成败调整|44|352|0|396|352|')
    for k,g in sorted(rows.items()):
        for t,name in NAMES.items():
            v=g[t]
            print(f"|{k}|{name}|{44-v['clue_lift']}|{352-v['other_lift']}|{v['new']}|{v['fail']}|{v['nonclue']}|")
    print()
    print(f"到 {age} 千轮，动态重开组原来 396 次失败中有 {a['clue_lift']+a['other_lift']} 次转为成功，同时新增 {a['new']} 次失败，其中超力 {a['table'][5][1]} 次。这里的新增是相对十万轮同一次评测而言，不能仅据此断定模型把以前学会的动作忘了。")
    print()
    p=rows[str(age)]['P']
    gap=p['fail']-a['fail']
    e=p['new']-a['new']
    u=a['clue_lift']-p['clue_lift']
    v=a['other_lift']-p['other_lift']
    assert gap==e+u+v
    print(f'在这一点，动态重开相对原库的净成功差为 {gap:+d} 次。原 44 次贡献 {u:+d}，其余 352 次贡献 {v:+d}，原成功试次贡献 {e:+d}。这项事后分组以十万轮动态重开为参照，用于定位变化，不能替代预先约定的整段比较。')
    print()
    print('## 如何核对')
    print()
    print('原件提供同次的初态、时限和结局。自由下落、手腕微调和移开手臂的证据来自另做的仿真对照。按原失败编号做互斥分组，四组对应的 12 个初态在本批没有其他试次落在余下两组。其余 352 次留作待解释，无法由这次筛查认定正常。')
    print()
    print(f'复算入口为 cause_cohort.py 和 cause_cohort_note.py。汇总 causeCohort120x{age}.json 保留匿名编号及每套六组对应的五种结局。读取并核对 {(81+3*len(rows))*5} 份五库逐局原件，逐套检查成功、超力、越界、关节超速、纯超时之和。')


if __name__=='__main__':
    at=int(sys.argv[2])
    render(read(Path(sys.argv[1]),at),at)
