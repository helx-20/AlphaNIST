"""Bind the pre-overflow diagnostic and the first trained quartet checkpoint to the original 84k actor."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ('大齿轮', '16 毫米销', '12 毫米销', '圆杆', 'RJ45')
KEYS = ('gear_mesh_large', 'peg_insert_16mm', 'peg_insert_12mm', 'rod_insert_8mm', 'rj45')
ACTORS = ['717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa', 'd79e67ba4dfd2bc1c4b9018b91d100e0acbfa14b192485bc561aff957bc4f0ac', '7496134b5504fc52ec192b5a2ec1e11453b92a1e2a9055528b39a7bc4d697759']
EVAL = ('共同起点 84,000', '常规排列 85,000', '按梯度重抽 85,000')


def read(name):
    return json.loads((ROOT / (name+'.json')).read_bytes())


def check():
    stop = read('cleanBaseStop130')
    assert stop['earlier_checkpoint'] == ACTORS[1] and stop['early_point'] == 85000
    assert stop['updates_before_stop'] == 1327 and not stop['included_in_registered_results']
    source = read('cleanEarlySources132')
    for m,mode in zip(source,('base','rows'),strict=True):
        z=source[m]
        assert z['method']==mode and z['parent']==ACTORS[0]
        assert z['updates']==1000 and z['steps']==262144000
        assert z['checkpoint']['tail']==352 and z['checkpoint']['iteration']==85000
        assert z['checkpoint']['sha']==ACTORS[1+(mode=='rows')]
        assert z['screen']=='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
    assert source['base']['sha_launch']==stop['sha_launch']
    pairs=[read('cleanEarly'+k+'132') for k in ('Base','Rows','Pair')]
    panels = [pairs[0]['panels'][0],pairs[0]['panels'][1],pairs[1]['panels'][1]]
    for k,v in enumerate(panels):
        assert v['actor']==ACTORS[k] and len(v['sha'])==5 and v['scale']==1
        assert v['counts'][0]==102400 and v['counts'][1]+v['counts'][-1]==102400
    for p,(l,r) in zip(pairs,((0,1),(0,2),(1,2)),strict=True):
        assert p['panels']==[panels[l],panels[r]] and p['comparable'] and not any(p['unequal_initial'])
        assert p['screen']==source['base']['screen'] and len(p['detail'])==25
        assert sum(x['slots'] for x in p['detail'])==37529
        assert sorted(p['tasks'])==sorted(KEYS)
        for k in list(KEYS)+[None]:
            d=p['tasks'][k] if k else p['all']
            a=np.array([x['matrix'] for x in p['detail'] if not k or k==x['task']]).sum(0)
            assert np.array_equal(a,d['matrix']) and a.sum()==d['n']==(20480 if k else 102400)
            assert int(a[1:,0].sum())==d['saved'] and int(a[0,1:].sum())==d['lost']
            assert d['new']-d['old']==d['saved']-d['lost']==d['change'][0]
            assert sum(d['change'])==0
    return panels,pairs


def table(head,rows):
    print('|'+ '|'.join(head)+'|')
    print('|'+ '|'.join(['---']*len(head))+'|')
    for r in rows:
        assert len(r)==len(head)
        print('|'+ '|'.join(map(str,r))+'|')
    print()


def emit():
    panels,pairs=check()
    print('# 修正仿真器续训首千轮，常规排列与按梯度重抽\n')
    a,b,c=[d['counts'][1] for d in panels]
    print(f'按梯度重抽组与常规组相差 {c-b:+,} 局，折合 {(c-b)/1024:+.4f} 个百分点。两组相对 84,000 轮起点分别变化 {c-a:+,}、{b-a:+,} 局。单个训练种子的首个观察点只看方向。\n')
    print('两组各从同一模型续训 1,000 轮，走过 262,144,000 个环境步。开局分布相同。常规组把数据打乱后分成四批，训练五遍。重抽组在每四行中按策略梯度大小分配抽取概率，每行至少 5%，抽到后按概率倒数补权。固定参数和已采好的数据池，每个指定小批的梯度期望都等于原池均值。连续更新后参数会变化。\n')
    print('常规组第 1,328 轮更新前，有一个环境的接触约束超过 384 行，保护检查中断了训练。两组在第 1,000 轮各自保存的模型都已通过后续 352 步检查。这里保留溢出前的首点供查阅。正式比较中，常规组使用扩到 512 行后从头续训的两个检查点，单独计算。\n')
    print('## 五库原噪声，每组 102,400 局\n')
    table(['模型','成功率','成功','超力','其他安全失败','纯超时','总失败'], [
        [name, f'{v[1]/1024:.4f}%', f'{v[1]:,}',v[2],v[6]-v[2],v[5],v[7]]
        for name,d in zip(EVAL,panels) for v in [d['counts']]])
    print('## 同一次测试中，哪些结果变了\n')
    rows=[]
    for tag,r in zip(('常规减起点','重抽减起点','重抽减常规'),pairs):
        y=r['all']
        lo,hi=y['ci95_pp']
        rows.append([tag,y['saved'],y['lost'],y['common_failure'],f"{y['change'][0]:+}",f"{y['pp']:+.4f}",f"[{lo:+.4f}, {hi:+.4f}]"])
    table(['比较','转成功','转失败','两边都失败','净增成功','差值（百分点）','单项 95% 区间'],rows)
    print('五库中同库、同任务、同一初态和道号逐次配对。40 批起始观测摘要逐一核对。区间按 37,529 个初态槽聚类估计，只反映测试抽样波动。设备有差异，单项区间未校正多重比较，不能推断训练种子间的波动。\n')
    print('## 重抽相对常规的变化，按任务分开看\n')
    part=[]
    for label,key in zip(LABELS,KEYS):
        y=pairs[-1]['tasks'][key]
        part.append([label,y['old'],y['new']]+[f"{v:+}" for v in y['change']])
    table(['任务','常规成功','重抽成功','成功变化','超力变化','其他安全失败变化','超时变化'],part)
    print('五项任务各 20,480 局。每行后四列相加为零。所有测试都用修正后的求解器和初态库，动作噪声取各模型训练值，沿用原来的 40 毫秒末判定。\n')
    print('模型摘要前八位按表中顺序为 '+'、'.join(v[:8] for v in ACTORS)+'。复算时用 clean_pair.py 按五库原件重建三份成对汇总，再用 clean_early_note.py 核对模型、起点、逐库矩阵和总数。')


if __name__=='__main__':
    emit()
