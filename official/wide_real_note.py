"""Summarize training weights by original training slot across the two half-windows."""
from pathlib import Path
import sys,json,hashlib,math

ZH=['大齿轮','16 毫米销','12 毫米销','圆杆','RJ45','五项合并']
LABELS={'fresh':'从头','restarted':'读档','all':'合并'}
EVENTS={'all':'合计','early':'前八步安全失败','rest':'其余失败'}


def read(root,arms):
    tables={}
    for k in (88,92):
        for m in arms:
            f=f'wideObserved{k}{m}.json'
            d=json.loads((root/f).read_bytes())
            assert d['age']==k and d['arm']==m and d['split']==64000 and d['end']==127650
            assert len(d['rows'])==6 and d['rows'][-1]['n']==262144
            for name,h in d['inputs'].items():
                assert Path(name).name==name and hashlib.sha256((root/name).read_bytes()).hexdigest()==h
            ranks=d['ranks']
            cells=d['rows'][-1]['cells']
            assert cells['fresh']['all']['failures']==sum(x['fresh_failures'] for x in ranks)
            assert (cells['restarted']['all']['failures']>0)==(m in ('VR','MR'))
            assert len(ranks)==2 and [r['seed'] for r in ranks]==[80+(k-88)//2,81+(k-88)//2]
            for r in d['rows']:
                for source,c in r['cells'].items():
                    for t in c.values():
                        for key in ('loss','raw'):
                            a=t[key]
                            assert a['top']==(r['n']+99)//100
                            assert 0<=a['slots']<=min(r['n'],t['failures'])
                            close=math.isclose
                            assert close(a['left']+a['right'],a['mass'])
                            assert close(a['left2']+a['right2']+2*a['cross'],a['square'])
                            if a['mass']:
                                assert close(a['ess'],a['mass']**2/a['square'])
                            if a['left']*a['right']:
                                assert close(a['match'],a['cross']/a['left']/a['right'])
            tables[k,m]=d['rows']
    return tables


def line(*cells):
    print('| '+' | '.join(str(c) for c in cells)+' |')


def value(x,scale=1,fmt=',.0f'):
    return format(x*scale,fmt) if x is not None else '—'


def render(root,full):
    arms=('M','V','MR','VR') if full else ('M','MR')
    tabs=read(root,arms)
    print('# 真实训练中的失败来自多少个初态？\n')
    print('M 按历史成败分配额外份数。'+('V 在相同份数下分散到更多初态。' if full else '')+
          '带 R 的组允许从安全失败前八步重开。每段独立统计，把两卡同一原始训练初态合并，每次失败只记终止行的归一化损失权重。'
          '保留起步不晚于第 127,650 步的开局，重开的步数从读档后算。详细定义见[统计方案](WIDE_EXPOSURE_CN.md)。\n')
    print('## 实际覆盖和前后半段的重合\n')
    print('有效初态数越大，失败权重越分散。最重 1% 指权重最高的 1% 原初态占全部失败权重的比例。'
          '重合率按前后半段各自归一，再把每个初态两段较小的份额加起来。末列是从前后半段按失败权重各抽一次，'
          '每百万对抽到同一初态的期望次数。五项合并后重新计算。\n')
    line('轮次（千）','组','起步','失败次数','出现过失败的初态','有效初态','最重 1%','重合率','同初态/百万对')
    line('---','---','---',*['---:']*6)
    for (k,m),rows in tabs.items():
        for src in (LABELS if m.endswith('R') else ('fresh',)):
            t=rows[-1]['cells'][src]['all']
            a=t['loss']
            line(f'{k-4}–{k}',m,LABELS[src],f"{t['failures']:,}",f"{a['slots']:,}",value(a['ess']),
                 value(a['top_share'],1,'.2%'),value(a['overlap'],1,'.2%'),value(a['match'],1e6,'.1f'))
    if full:
        print('\n## 换表后，各任务有效初态数变成原来的多少倍？\n')
        print('每项都用实际失败权重。合并早败和其余失败时先按初态加权重，再算有效数。'
              '任务分别算，故各列无需相加。横线表示一组没有对应失败。\n')
        line('轮次（千）','对照','起步','失败类型',*ZH)
        line('---','---','---','---',*['---:']*6)
        for k in (88,92):
            for x,y in [('V','M'),('VR','MR')]:
                for src in (LABELS if x.endswith('R') else ('fresh',)):
                    for h in EVENTS:
                        def ratio(i):
                            a,b=[tabs[k,g][i]['cells'][src][h]['loss']['ess'] for g in (x,y)]
                            return value(a/b,1,'.3f') if a and b else '—'
                        line(f'{k-4}–{k}',x+'/'+y,LABELS[src],EVENTS[h],*[ratio(i) for i in range(6)])
    print('\n## 每项任务的失败覆盖\n')
    line('轮次（千）','组','任务','失败次数','出现过失败的初态','有效初态','最重 1%','重合率','同初态/百万对')
    line('---','---','---',*['---:']*6)
    for (k,m),rows in tabs.items():
        for i,name in enumerate(ZH[:5]):
            t=rows[i]['cells']['all']['all']
            a=t['loss']
            line(f'{k-4}–{k}',m,name,f"{t['failures']:,}",f"{a['slots']:,}",value(a['ess']),
                 value(a['top_share'],1,'.2%'),value(a['overlap'],1,'.2%'),value(a['match'],1e6,'.1f'))
    print('\n前后半段共用一条训练过程，策略、抽样表和读档机会都会变。以上只描述本次训练分布。'
          '某个初态没有失败可能是策略已能完成，也可能是没抽到。有效初态数没有计算成功局、整局梯度或策略更新方差。\n')
    print('逐项记录见 '+'、'.join(f'[{m} 第 {k} 千轮](wideObserved{k}{m}.json)' for k,m in tabs)+'。')


if __name__=='__main__':
    assert sys.argv[2] in ('base','full')
    render(Path(sys.argv[1]),sys.argv[2]=='full')
