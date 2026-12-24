"""Readable paired coverage across the successive opening distributions."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from drift_scores import periods,AGES,REFERENCE,BANK,TABLE,TASKS
from grow_family_note import LABELS


def check(folder,name):
    d=json.loads((folder/('drift68'+name+'.json')).read_bytes())
    assert d['method']=='grow'+name.lower() and d['stem']==f'SearchGrow{name.lower()}S68U7000'
    path=folder/(d['stem']+'.json')
    assert d['proof']==sha256(path.read_bytes()).hexdigest()
    a=json.loads(path.read_bytes())
    assert not a['solver_faults'] and d['reference']==REFERENCE and d['bank']==BANK
    assert d['models']==['initial','frozen58','current'] and d['comparison']==d['models'][:2]
    assert d['categories']==['both','older_only','current_only','neither']
    assert d['cuts']==[.01,.1] and d['groups']==['all',*TASKS] and d['counts']==['safety','timeout']
    assert d['tables'][:2]==[TABLE,a['reference']['table']] and len(set(d['tables']))==5
    assert (a['entropy_on'],a['entropy_off'])==(6000,1000)
    prior=[0,0]
    for i,(v,(lo,hi,j)) in enumerate(zip(d['windows'],periods(7000),strict=True)):
        assert v['start']==58000+1000*i and v['using']==AGES[j]*1000 and (lo,hi)==(v['first'],v['last'])
        if j:
            p=a['refresh'][j-1]['fit']
            assert p['stop']+350==p['at']<lo
        for r,z in enumerate(v['by_rank']):
            assert prior[r]<=z['first']<z['after']<=a['ranks'][r]['total_draws']
            prior[r]=z['after']
            if i in (2,4,6):
                assert z['first']==a['ranks'][r]['versions'][j-1]
        all_,*detail=v['groups']
        assert len(detail)==5
        assert all_['draws']==sum(t['draws'] for t in v['by_rank'])
        assert sum(all_['raw'])==sum(t['failed'] for t in v['by_rank'])
        for field in ('draws','raw','weighted_draws','failure'):
            np.testing.assert_allclose(all_[field],np.sum([g[field] for g in detail],axis=0))
        for g in v['groups']:
            w=sum(g['failure'])
            assert np.isclose(g['prevalence'],w/g['weighted_draws'])
            for k in ('local','global'):
                y=g[k]
                x=np.array(y['hit']).sum(2)
                z=np.array(y['overlap'])
                assert z.shape==(2,2,4) and z.min()>=0
                np.testing.assert_allclose(z.sum(2),w)
                np.testing.assert_allclose(x[:2],z[:,:,0]+z[:,:,1],atol=1.e-8)
                np.testing.assert_allclose(np.tile(x[2],(2,1)),z[:,:,0]+z[:,:,2],atol=1.e-8)
                if i<2:
                    assert not z[1,:,1:3].any()
        for k in ('local','global'):
            for f in ('hit','target','overlap'):
                np.testing.assert_allclose(all_[k][f],np.sum([g[k][f] for g in detail],0),atol=1.e-8)
    return d['windows']


def values(g,key='global'):
    return np.array(g[key]['hit']).sum(2)/sum(g['failure'])


def row(v):
    return f"{v['start']//1000}–{v['start']//1000+1}"


def main(root):
    tracks=[('不分裂',check(root,'Plain')),('分裂',check(root,'Tree'))]
    print('# 旧版 criticality 会漏掉多少后期失败？\n')
    print('固定同一批后期训练开局，按三版首帧分数分别排序，比较最高风险的一小部分初态能覆盖多少失败。初版用于第 54,000 轮起步，冻结版停止在第 58,000 轮，现用版每 2,000 轮更新一次。\n')
    print('**后期更新有助于找到风险更集中的开局。同一版本从第一个千轮用到第二个千轮，覆盖率没有持续下降。** 这些结果支持保留后续更新。把间隔再缩短一半，是否能提高策略最终成功率，需要同起点续训来回答。\n')
    print('## 全库混排后的失败覆盖率\n')
    print('每格按初版、冻结版、现用版排序。前 1% 和前 10% 按五任务等权的目标概率划分，覆盖率分母为同一行的全部校正失败权重。基率是校正后的失败比例。轮次单位为千轮。\n')
    print('| 训练 | 区间 | 现用版 | 合格开局 | 失败基率 | 前 1% 覆盖率 | 前 10% 覆盖率 |')
    print('|---|---|---:|---:|---:|---|---|')
    def series(a):
        return ' / '.join(f'{z:.2%}' for z in a)
    for label,arr in tracks:
        for v in arr:
            g=v['groups'][0]
            c=values(g)
            mode=' 关熵' if v['start']==64000 else ''
            print(f"| {label} | {row(v)}{mode} | {v['using']//1000} | {g['draws']:,} | {g['prevalence']:.3%} | {series(c[:,0])} | {series(c[:,1])} |")
    print()
    print('## 固定同一版本，第二个千轮比第一个千轮如何？\n')
    print('这里只看开熵阶段，不跨更新边界。正值表示后半段覆盖率更高。两半的策略和实际失败构成仍会变化，差值只描述这两段经历。\n')
    print('| 训练 | 版本 | 前 1% 覆盖变化（百分点） | 前 10% 覆盖变化（百分点） |')
    print('|---|---:|---:|---:|')
    for label,arr in tracks:
        for a,b in zip(arr[:6:2],arr[1:6:2],strict=True):
            assert a['using']==b['using']
            diff=100*(values(b['groups'][0])[2]-values(a['groups'][0])[2])
            print(f"| {label} | {a['using']:,} | {diff[0]:+.2f} | {diff[1]:+.2f} |")
    print()
    print('## 换表后新覆盖和漏掉的失败\n')
    print('比较冻结的 58,000 轮版与现用版。单位为全部失败权重的百分比。新增只算现用版覆盖而冻结版遗漏的部分，漏掉只算冻结版覆盖而现用版遗漏的部分。两者相减是净变化。\n')
    print('| 训练 | 区间 | 前 1% 新增 | 前 1% 漏掉 | 前 10% 新增 | 前 10% 漏掉 |')
    print('|---|---|---:|---:|---:|---:|')
    for label,arr in tracks:
        for v in arr[2:]:
            g=v['groups'][0]
            y=np.array(g['global']['overlap'][1])/sum(g['failure'])
            print(f"| {label} | {row(v)} | {y[0,2]:.2%} | {y[0,1]:.2%} | {y[1,2]:.2%} | {y[1,1]:.2%} |")
    print()
    print('## 每万次校正开局，现用版比冻结版多覆盖几次失败？\n')
    print('上一表以失败总权重为分母。这里改用所有合格开局的初态权重为分母，方便比较失败基率不同的阶段。关熵后两条训练的失败基率均接近减半，前 1% 多覆盖的失败占比涨得较多，按每万开局计数的增幅小得多。\n')
    print('| 训练 | 区间 | 前 1% 额外覆盖 | 前 10% 额外覆盖 |')
    print('|---|---|---:|---:|')
    for label,arr in tracks:
        for v in arr[2:]:
            g=v['groups'][0]
            z=np.asarray(g['global']['hit']).sum(2)
            a=(z[2]-z[1])*10000/g['weighted_draws']
            np.testing.assert_allclose(a,(values(g)[2]-values(g)[1])*10000*g['prevalence'])
            print(f"| {label} | {row(v)} | {a[0]:+.2f} | {a[1]:+.2f} |")
    print()
    print('## 五项任务的覆盖率\n')
    print('这里在每个任务内部取前 1% 和前 10%，分母为该任务的失败权重。这个诊断没有改变实际的全库混合抽样。每格仍是初版、冻结版、现用版。\n')
    for k,title in enumerate(LABELS,1):
        print('### '+title+'\n')
        print('| 训练 | 区间 | 失败基率 | 前 1% 覆盖率 | 前 10% 覆盖率 |')
        print('|---|---|---:|---|---|')
        for label,arr in tracks:
            for v in arr:
                g=v['groups'][k]
                c=values(g,'local')
                print(f"| {label} | {row(v)} | {g['prevalence']:.3%} | {series(c[:,0])} | {series(c[:,1])} |")
        print()
    print('## 统计方式与限制\n')
    print('每千轮有 32,000 个环境步。按实际重置时刻取样，剔除每段末尾留不满 350 步的开局。换表当步的重置仍用旧表，剔除这一时刻。关熵前后分段统计，64,000 到 65,000 轮整段关熵。两条策略各自用自己的开局、分类器和轨迹。每个区间对三版排序用完全相同的开局与结局，没有用未来重训的分类器回看更早的开局。\n')
    print('开局权重用当时的目标概率除以实际抽样概率。失败按终止路径加总，计入分裂分摊和低风险抽签幸存的补偿，不使用 PPO 每批归一化权重。基率分母包含全部合格开局，抽签移除的开局也在内。安全失败和纯超时都算失败。对边界同分初态按比例计入，计算两版重叠时对同一初态使用相同的分数并列处理顺序。\n')
    print('后续训练可以反复抽到相同的训练初态。更新有可能记住熟悉的开局，不能把这里的覆盖率直接当成新初态的泛化能力。策略由实际使用的抽样表训练，换表后的训练轨迹本身也会改变。因此这些比较只衡量已有记录上的风险排序，不估计换表后成功率的因果变化。\n')
    print('[不分裂计数](drift68Plain.json) · [分裂计数](drift68Tree.json) · [复算程序](drift_scores.py) · [更新时的留出检查](GROW_REFRESH_CN.md) · [五库成功率](GROW_EVAL_CN.md)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
