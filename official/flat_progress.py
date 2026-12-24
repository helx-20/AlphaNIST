"""Check the comparative record before printing changes in the two equal-budget margins."""
from pathlib import Path
import sys
from fixed_five import verify
from grow_progress import here,digest,same,effect,signed,LABEL


COLUMNS=('uniform','plain','tree')
LABELS={'uniform':'均匀 PPO',**LABEL}
OLD=('flatplain59','flowplain59','flowtree59')
KIND=('even','growplain','growtree')
OUTCOMES=('clean','safety','timeout','by100')


def check_effects(d,early,new):
    for field in OUTCOMES:
        e=d['effects'][field]
        index=OUTCOMES.index(field)
        u,p,t=new
        a,b,c=OLD
        def terms(*names):
            return {n:(1 if i%2==0 else -1) for i,n in enumerate(names)}
        expected=dict(plain=terms(p,u),tree=terms(t,u),early_plain=terms(b,a),early_tree=terms(c,a),
                      delta_uniform=terms(u,a),delta_plain=terms(p,b),delta_tree=terms(t,c),
                      change_plain=terms(p,u,a,b),change_tree=terms(t,u,a,c))
        assert set(e)==set(expected)
        for k,z in e.items():
            assert z['coefficients']==expected[k]
            assert len(z['by_task'])==len(z['by_bank'])==5
            if field!='by100':
                col=('by_task','safety','timeout')[index]
                delta=lambda get:sum(v*get(n) for n,v in expected[k].items())
                assert z['by_task']==[delta(lambda n:d['totals'][n][col][j]) for j in range(5)]
                assert z['by_bank']==[delta(lambda n:sum(row['models'][n][col])) for row in d['records']]
            assert z['net']==sum(z['by_bank'])==sum(z['by_task'])
            assert z['net']==sum(d['counts'][n][field]*x for n,x in z['coefficients'].items())
            effect(z)
        for j,m in enumerate(COLUMNS):
            count=lambda name:d['counts'][name][field]
            assert e['delta_'+m]['net']==count(new[j])-count(OLD[j])
            if j:
                assert e[m]['net']==count(new[j])-count(new[0])
                assert e['early_'+m]['net']==count(OLD[j])-count(OLD[0])
                assert e['change_'+m]['net']==e[m]['net']-e['early_'+m]['net']
                assert e['change_'+m]['net']==e['delta_'+m]['net']-e['delta_uniform']['net']
                prior=early['pairs'][OLD[j][:-2]+'_minus_flatplain']['outcomes'][field]
                x=e['early_'+m]
                for key in ('net','by_task','by_bank','lost','won'):
                    assert x[key]==prior[key]
                assert abs(x['macro']['pp']-prior['macro']['pp'])<1.e-10
                assert all(abs(a-b)<1.e-10 for a,b in zip(x['macro']['interval'],prior['macro']['interval'],strict=True))
    e=d['effects']['clean']
    family=d['simultaneous']
    assert family['family']==['plain','tree'] and family['radius']>=0
    for m in ('plain','tree'):
        center=e[m]['macro']['pp']
        for end,mult in zip(family['intervals'][m],(-1,1),strict=True):
            assert abs(end-center-mult*family['radius'])<1.e-10


def reports(root,last=65):
    assert 59<=last<=65
    early=here(root,'catalog59.json')
    parent=here(root,'catalog58.json')
    fixed=verify(early)
    assert verify(parent)==fixed
    prev=None
    seen=set()
    for k in range(59,last+1):
        new=tuple(m+str(k) for m in KIND)
        d=here(root,f'even{k}.json')
        assert verify(d)==fixed and d['at']==1000*k and d['endpoint']==(k==65)
        assert d['bootstrap']==5000 and tuple(d['order'])==(*OLD,*new)
        assert set(d['checks'])=={'catalog58.json','catalog59.json',f'grow{k}.json'}
        assert all(digest(root/file)==h for file,h in d['checks'].items())
        same(d,early,OLD)
        ref=here(root,f'grow{k}.json')
        same(d,ref,new[1:])
        for m in OLD:
            assert d['counts'][m]==early['counts'][m[:-2]]
        for m in new[1:]:
            assert d['counts'][m]==ref['counts'][m]
        for m in d['order']:
            a,c=d['totals'][m],d['counts'][m]
            assert a['success']==c['clean'] and sum(a['safety'])==c['safety'] and sum(a['timeout'])==c['timeout']
            assert 0<=c['by100']<=c['by200']<=c['by350']<=c['clean']
        for name,source in zip(new,OLD,strict=True):
            tr=d['training'][name]
            assert tr['sha']==d['totals'][name]['sha'] and tr['sha'] not in seen
            seen.add(tr['sha'])
            assert tr['parent']==parent['totals'][source[:-2]+'58']['sha']
            assert tr['age']==k*1000 and tr['entropy_off']==(1000 if k==65 else 0)
            assert tr['entropy_on']==(min(k,64)-58)*1000
            assert sum(a[0] for a in tr['training'])==(k-58)*262144000
        flat=d['training'][new[0]]
        if prev is not None:
            for key in ('table','ratio','pilot','parent','first','initial'):
                assert flat[key]==prev[key]
        prev=flat
        check_effects(d,early,new)
        yield k,d


def rows(folder,last):
    panel=dict(reports(folder,last))
    result={}
    for k in range(55,59):
        d=here(folder,f'catalog{k}.json')
        assert verify(d)==verify(panel[last])
        result[k]={m:d['counts'][v[:-2]] for m,v in zip(COLUMNS,OLD,strict=True)}
        if k==55:
            result[54]={m:d['counts']['adaptive54'] for m in COLUMNS}
    end={m:panel[last]['counts'][v] for m,v in zip(COLUMNS,OLD,strict=True)}
    for k,d in panel.items():
        result[k]={m:d['counts'][v+str(k)] for m,v in zip(COLUMNS,KIND,strict=True)}
    assert all(v['clean']==100823 for v in result[54].values())
    return panel,dict(sorted(result.items())),end


def interval(v):
    return f'[{v[0]:+.3f}, {v[1]:+.3f}]'.replace('-','−')


def render(folder,last):
    panel,data,prior=rows(folder,last)
    report=panel[last]
    measures=report['effects']
    e=measures['clean']
    print('# 延长训练与同预算均匀 PPO 的比较\n')
    print(f"第 {last},000 轮，均匀 PPO 成功率 **{data[last]['uniform']['clean']/1024:.3f}%**，"
          f"更新风险后只重采初态 **{data[last]['plain']['clean']/1024:.3f}%**，"
          f"加分裂 **{data[last]['tree']['clean']/1024:.3f}%**。"
          f"相对均匀组的成功局数分别为 {signed(e['plain']['net'])} 和 {signed(e['tree']['net'])}。")
    if last==65:
        print('\n三组都在 64,000 轮后关熵，收尾 1,000 轮。'
              '从共同的 54,000 轮起点出发，每组共用 2,883,584,000 个训练步。')
    else:
        print('\n延长组当前只测到了开熵阶段。预定主比较在第 65,000 轮。')
    print('\n每组只有一条训练轨迹。五库反复用于开发，按初态重抽的区间没有覆盖训练波动。'
          '[预定比较与起点](FLAT_CN.md) · [两种重采样的曲线](GROW_EVAL_CN.md)\n')
    print('![均匀和两种重采样的成功率及每千轮的净增成功局数](flatCurve65.png)\n')
    print('## 同轮次的五任务等权成功率\n')
    print('每个检查点单独运行 102,400 局，统一使用随机动作、0.9 倍限幅、15 秒。'
          '第 58,000 轮保存后分两种走法。原训练连续关熵到 59,000。延长训练在各自保存点重置仿真并继续开熵。'
          '下表最后两列是相对同轮均匀组的净增成功局数。\n')
    print('| 轮次 | 均匀 PPO | 不分裂 | 加分裂 | 不分裂净增 | 加分裂净增 |')
    print('|---|---:|---:|---:|---:|---:|')
    def line(label,v):
        u,p,t=[v[m]['clean'] for m in COLUMNS]
        print(f'| {label} | {u/1024:.3f}% | {p/1024:.3f}% | {t/1024:.3f}% | {signed(p-u)} | {signed(t-u)} |')
    for k,v in data.items():
        if k==59:
            line('59,000 原收尾',prior)
        line(f'{k},000'+(' 延长' if k>=59 else ''),v)
    print(f'\n## 第 {last},000 轮相对均匀组的差异\n')
    print('成功率差和 95% 区间的单位为百分点。两项同时区间只覆盖此轮不分裂、加分裂各自减均匀组的成功率差。'
          '它用两项配对重抽误差绝对值中较大者的第 95 百分位作为半宽。其余列单位为局，失败列负数表示减少。\n')
    print('| 方法 | 成功 | 成功率差与逐项区间 | 两项同时区间 | 安全失败 | 纯超时 | 百步内成功 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m in ('plain','tree'):
        band=interval(report['simultaneous']['intervals'][m])
        print(f"| {LABELS[m]} | {signed(e[m]['net'])} | {effect(e[m])} | {band} | "
              +' | '.join(signed(measures[v][m]['net']) for v in OUTCOMES[1:])+' |')
    print('\n## 各自与原 59,000 轮相比\n')
    print('前三行是各自延长版减原 59,000 轮。最后两行是各法相对均匀组的差距变化，即前两种重采样的各自增量再减均匀组增量。' +
          ('在同为第 59,000 轮时，两个版本的差别包含仿真重启和熵设置。训练步数及风险更新次数相同。\n' if last==59 else
           '这些变化同时包含仿真重启、训练预算以及重采样组新增风险更新的影响。\n'))
    print('| 比较 | 成功变化 | 成功率变化与逐项区间，百分点 | 安全失败 | 纯超时 | 百步内成功 |')
    print('|---|---:|---:|---:|---:|---:|')
    items=[(LABELS[m],'delta_'+m) for m in COLUMNS]+[(LABELS[m]+'相对均匀组的变化','change_'+m) for m in LABEL]
    for name,k in items:
        print(f"| {name} | {signed(e[k]['net'])} | {effect(e[k])} | "
              +' | '.join(signed(measures[v][k]['net']) for v in OUTCOMES[1:])+' |')
    print('\n## 分任务净增成功局数\n')
    print('| 比较 | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,k in [(LABEL[m]+'减均匀组',m) for m in LABEL]+items:
        print('| '+name+' | '+' | '.join(signed(x) for x in (*e[k]['by_task'],e[k]['net']))+' |')
    print('\n按表、任务、初态槽配对重抽 5,000 次，同一初态的重复局始终一起抽取。'
          '所有比较共享同一批 37,530 个槽。中间轮次只用于描述曲线，不进入方法选择。\n')
    print(' · '.join(f'[{k},000](even{k}.json)' for k in panel)+' · [原始比较](flat_suite.py) · [核验和制表](flat_progress.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
