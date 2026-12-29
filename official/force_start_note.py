"""Verify two training-only tables and calculate the registered high-low contrasts."""
import json,sys
from pathlib import Path
import hashlib
import numpy as np
from force_note import TASKS
from force_start_pose import TAGS,TASKS as CODES,FEATURES,RATES,SUMS

ZH=('随机','已装入','接近装好','拾取','抓持近目标','已抓持','接近抓持')
KEYS=('横向距离','倾角和','轴向高度')
AGES=('88','92','96','100')


def verify(root):
    f=(root/'forceStart105.json').read_bytes()
    subset=json.loads(f)
    allrows=json.loads((root/'forceTag105.json').read_bytes())
    assert allrows['previous']==hashlib.sha256(f).hexdigest()
    for k in ('history','future','tasks','tags','bank'):
        assert allrows[k]==subset[k]
    assert tuple(subset['tasks'])==CODES and tuple(subset['tags'])==TAGS
    assert tuple(subset['features'])==FEATURES and tuple(subset['rates'])==RATES and tuple(subset['sums'])==SUMS
    size=np.asarray(subset['sizes'])
    assert size.tolist()==allrows['cells'] and size.sum()==262144 and size.shape==(35,)
    np.testing.assert_allclose(size/np.tile(size.reshape(7,5).sum(0),7)/5,allrows['mass']['equal'])
    for arm,v in allrows['mass'].items():
        assert abs(sum(v)-1)<1.e-10 and min(v)>0
    assert list(allrows['windows'])==list(AGES)
    for age,window in allrows['windows'].items():
        z=np.asarray(window['by_cell'])
        assert z.shape==(35,7) and z.min()>=0 and (z[:,0]==z[:,1:].sum(1)).all()
        np.testing.assert_array_equal(z.sum(0)[[0,2,3,1]],np.array(subset['counts'][age])[[0,2,3,4]])
        for arm,values in window['contribution'].items():
            a=np.asarray(values)
            assert a.shape==(35,7) and a.min()>=0 and np.all(a[:,6]<=a[:,2]+1.e-11)
            np.testing.assert_allclose(a[:,:6].sum(1),allrows['mass'][arm])
    for key,parts in subset['groups'].items():
        seen=set()
        j=FEATURES.index(key)
        for row in parts:
            t,l,b=row['task'],row['tag'],row['bin']
            assert (t,l,b) not in seen and t in range(5) and l in range(7) and b in range(5)
            seen.add((t,l,b))
            assert row['n']>=40 and row['low']['slots']+row['high']['slots']<=row['n']
            assert row['high']['position'][j]-row['low']['position'][j]>=.1-1.e-9
            assert abs(row['n']/size[t::5].sum()*.2-row['mass'])<1.e-12
            for side in ('low','high'):
                e=row[side]
                assert e['slots']>=row['n']/4
                for age,v in e['endpoints'].items():
                    n,d,c,y,s=v['sums']
                    assert n>=d>=c>=0 and n-d>=y>=0 and c+y+s<=n
                    a=np.array(v['rates'])
                    assert np.all((a>=0)&(a<=1)) and a[2]<=a[0]+1.e-10 and a[4]<=a[2]+1.e-10
    return subset,allrows


def tails(rows,j):
    if not rows:
        return None
    w=np.array([r['mass'] for r in rows])
    result={'coverage':100*w.sum(),'layers':len(rows)}
    for side in ('low','high'):
        a=[row[side] for row in rows]
        y=np.array([[r['endpoints'][k]['rates'] for k in AGES] for r in a])
        m=np.average(y,axis=0,weights=w)
        assert m.shape==(4,5)
        conditional=np.divide(m[:,2],m[:,0],out=np.full(4,np.nan),where=m[:,0]>0)
        out=np.column_stack([m[:,1],m[:,2],conditional,m[:,4],1-m[:,3],m[:,0]])*10000
        result[side]=dict(n=sum(v['slots'] for v in a),value=np.average([v['position'][j] for v in a],weights=w),
                          prior=10000*np.average([v['old'][0] for v in a],weights=w),
                          windows=out,avg=out.mean(0))
    return result


def display(x):
    return '—' if not np.isfinite(x) else f'{x:+.2f}'


def line(scope,name,t):
    a,b=t['low'],t['high']
    delta=b['avg']-a['avg']
    return (f"| {scope} | {name} | {t['coverage']:.2f}% | {a['value']:.2f} → {b['value']:.2f} | "
            f"{b['prior']-a['prior']:+.2f} | "+" | ".join(display(q) for q in delta[:5])+" |")


def table():
    print('| 范围 | 变量 | 覆盖 | 低端 → 高端 | 历史 2–5 | 首步 | 第 2–5 步 | 到第二步后 | 另一次成功 | 全部失败 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')


def render(s,z):
    print('# 第 2–5 步超力与初态位姿\n')
    w=np.stack([x['by_cell'] for x in z['windows'].values()]).reshape(4,7,5,7)
    full=w.sum((0,2))
    early=full[:,3].sum()
    gear=w[:,6,0,3].sum()
    print(f'原库第 84–100 千轮训练合计出现 {early:,} 次第 2–5 步超力。'
          f'其中接近装好占 {100*full[2,3]/early:.1f}%，接近抓持占 {100*full[6,3]/early:.1f}%。'
          f'接近抓持的 {full[6,3]:,} 次中有 {gear:,} 次来自大齿轮。\n')
    print('只追第 2–5 步会把两种现象混在一起。以接近装好的初态为例，同任务、同历史频率档内，'
          '轴向高度较高的一组每万局在第 2–5 步多 7.64 次超力，首步却少 35.33 次超力，所有原因合计少失败 23.38 次。'
          '只看确实活到第二步的局，后续四步仍多 7.41 次超力。换成按倾角和分组，高端在第 2–5 步多 5.29 次超力，总失败也多 17.13 次。'
          '因此评估新抽样表时要看首步、随后几步和总失败有没有一起改善。\n')
    print('## 同样是超力，首步和随后几步的来源不同\n')
    print('下表左边看四段实际训练记录，右边看第 84 千轮的起始抽样概率。M 按成败加份，C 提高全部超力分数，B 只提高第 2–5 步的超力分数。\n')
    print('| 类别 | 完成局 | 首步超力 | 第 2–5 步 | 第 6 步起 | 原初态质量 | M | C | B |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,t in enumerate(ZH):
        m=[sum(z['mass'][k][5*i:5*i+5]) for k in ('equal','M','C','B')]
        print(f'| {t} | '+' | '.join(f'{v:,}' for v in full[i,[0,2,3,4]])+' | '+' | '.join(f'{x*100:.2f}%' for x in m)+' |')
    print('\n## 同一任务、类别和历史频率档内比较\n')
    print('按[分层方案](FORCE_START_POSE_CN.md)，比较每层最高四分之一减最低四分之一。'
          '距离和高度用毫米，倾角和用度。覆盖指保留层占整个参照库的概率。'
          '其余列按每万次计，正数表示高端更多。除历史列外，均为后续四段等权均值。\n')
    print('首步和第 2–5 步列按全部完成局计。到第二步后用实际走到第二步的局作分母。'
          '另一次成功指同一初态抽两次，第一次在第 2–5 步超力且第二次成功。横线表示分母为零。\n')
    table()
    groups=[('全库可比层',lambda r:True),('已装入',lambda r:r['tag']==1),('接近装好',lambda r:r['tag']==2),
            ('接近抓持',lambda r:r['tag']==6),('接近抓持的大齿轮',lambda r:r['tag']==6 and r['task']==0)]
    for scope,pick in groups:
        for j,key in enumerate(FEATURES):
            t=tails([r for r in s['groups'][key] if pick(r)],j)
            if t: print(line(scope,KEYS[j],t))
    print('\n## 四段与分任务结果\n')
    print('各段按全部完成局计的第 2–5 步超力变化，单位为每万次。\n')
    print('| 变量 | 任务 | 84–88 千轮 | 88–92 千轮 | 92–96 千轮 | 96–100 千轮 |')
    print('|---|---|---:|---:|---:|---:|')
    for j,key in enumerate(FEATURES):
        for i,name in enumerate((*TASKS,'全部')):
            t=tails([r for r in s['groups'][key] if i==5 or r['task']==i],j)
            if not t: continue
            y=t['high']['windows']-t['low']['windows']
            print(f'| {KEYS[j]} | {name} | '+' | '.join(display(x) for x in y[:,1])+' |')
    print('\n同档仍可能有历史风险差异，各变量还会同时变化。这里比较的是开局存档，'
          '与第一次碰撞前一帧相隔的步数因局而异。结果只描述现有训练数据，不能解释成位姿的因果效应。\n')
    print('[初态和分母](forceStart105.json) · [未筛选的类别计数](forceTag105.json)')


if __name__=='__main__':
    render(*verify(Path(sys.argv[1])))
