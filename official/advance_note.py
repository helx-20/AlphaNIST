"""Five-bank timeline of the unchanged baseline after 88k."""
from pathlib import Path
import sys,json
from advance_panel import ALIAS,SHARED,resolve
from fixed_five import STAMP,TASKS,verify
from grow_progress import same
from steady_report import check_names
from steady_source import digest
from steady_note import TASK_NAMES,pct,interval


def inputs(root):
    docs=[]
    for a in range(89,93):
        path=root/f'steady92plain{a}.json'
        d=json.loads(path.read_bytes())
        verify(d)
        groups,names,rules,refs=resolve(a)
        assert d['order']==names and d['group']==list(groups) and d['at']==1000*a and d['start']==88
        assert d['bootstrap']==5000 and d['tasks']==list(TASKS) and d['manifest']==STAMP
        assert d['slots']==37530 and d['trials']==102400
        check_names(88,'plain',a,{(ALIAS if k==SHARED else k):v for k,v in d['training'].items()})
        assert d['inputs']=={f:digest(root/f) for f in refs.values()}
        for k,f in refs.items():
            same(d,json.loads((root/f).read_bytes()),[k])
        for k in names:
            v=d['counts'][k]
            assert v['clean']==102400-v['safety']-v['timeout']==d['totals'][k]['success']
            assert d['training'][k]['sha']==d['totals'][k]['sha']
        for metric,items in d['pairs'].items():
            assert {z:r['coefficients'] for z,r in items.items()}==rules
            for z,r in items.items():
                assert r['net']==sum(d['counts'][k][metric]*c for k,c in rules[z].items())
                assert sum(r['by_task'])==sum(r['by_bank'])==r['net']
                assert abs(r['macro']['pp']-r['net']/1024)<1.e-10
                if metric=='clean':
                    assert r['net']==r['won']-r['lost']
                    assert r['by_task']==[sum(d['totals'][k]['by_task'][i]*c for k,c in rules[z].items()) for i in range(5)]
        docs.append(d)
    for steps in (36,4000):
        name='SearchGrowplainS82U'+str(steps)
        r=json.loads((root/(name+'.json')).read_bytes())
        assert r['parent']==docs[0]['training'][SHARED]['sha']
        assert r['stem']==name and r['updates']==steps and r['age']==88000+steps
        assert r['solver_faults']==0 and r['entropy_on']==steps and r['entropy_off']==0
        assert r['total']['steps']==8192*32*steps
        if steps==4000:
            assert r['model']['sha']==docs[-1]['training'][docs[-1]['order'][0]]['sha']
    return docs


def note(root):
    q=inputs(root)
    rows=[d['counts'][d['order'][0]] for d in q]
    start=q[0]['counts'][SHARED]
    delta=rows[-1]['clean']-start['clean']
    print('# 原训练数据组从 88,000 轮续训到 92,000 轮\n')
    print(f"末点成功率 **{pct(rows[-1]['clean'])}**，相对第 88,000 轮的成功局数变化为 {delta:+,} 局。"
          f"这四个点平均成功率为 {pct(sum(z['clean'] for z in rows)/4)}。")
    print('保留原开局库、风险重采样和熵系数 0.006。每千轮用模型自身动作噪声、七关节 0.9 倍限幅评测五库，共 102,400 局。\n')
    print('| 轮次 | 成功 | 成功率 | 安全失败 | 纯超时 | 相对 88,000 轮 | 相对上千轮 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    print(f"| [88,000](densePoint88.json) | {start['clean']:,} | {pct(start['clean'])} | {start['safety']:,} | {start['timeout']:,} | — | — |")
    for i,(d,v) in enumerate(zip(q,rows,strict=True),89):
        t=d['pairs']['clean']
        def stats(z):
            return f"{z['net']:+,} {interval(z['macro']['interval'])}"
        print(f"| [{i},000](steady92plain{i}.json) | {v['clean']:,} | {pct(v['clean'])} | {v['safety']:,} | {v['timeout']:,} | {stats(t['plain_start'])} | {stats(t.get('plain_adjacent',t['plain_start']))} |")
    print('\n两列比较为成功局数变化和成功率差的单项 95% 区间（百分点）。以下分任务相对 88,000 轮，每项各 20,480 局。\n')
    print('| 轮次 | '+' | '.join(TASK_NAMES)+' | 救回 | 新增失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,d in enumerate(q,89):
        z=d['pairs']['clean']['plain_start']
        print(f"| {i},000 | "+' | '.join(f'{a:+,}' for a in z['by_task'])+f" | {z['won']:,} | {z['lost']:,} |")
    print('\n按库和任务分层，37,530 个槽内全部抽样同步保留，配对重抽 5,000 次。多点仅作描述，不能据此估计重复训练的变动。')
    print('\n[续训方案](ADVANCE_BASE_CN.md) · [短测](SearchGrowplainS82U36.json) · [训练记录](SearchGrowplainS82U4000.json) · [配对程序](advance_panel.py)')


if __name__=='__main__':
    note(Path(sys.argv[1]))
