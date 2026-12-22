"""Plot seed changes on one development table, with the locked checks alongside."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def values(base):
    rows = []
    for host, codes, first in [('Original',['mean'],70), ('Parallel',['history','score','thin'],74)]:
        d = json.loads((base/f'revisit{host}.json').read_text())
        assert d['diagnostic_only'] and d['host'] == host.lower()
        metrics = d['effects']
        ref = d['reference']
        assert ref == d['evaluation']['models']['ordinary']['success']
        assert [r['seed'] for r in d['rows']] == list(range(first, first+4*len(codes), 2))
        for code in codes:
            sub = [r for r in d['rows'] if r['method']==code]
            assert len(sub)==2
            dev = d['evaluation']['models'][code]['success']
            for r in sub:
                assert r['net']==r['candidate']-r['ordinary']==r['won']-r['lost']
                assert r['initial_net']==dev-ref
                assert r['change_ordinary']==r['ordinary']-ref
                assert r['change_candidate']==dev-r['candidate']
                assert r['shrink']==r['initial_net']-r['net']==r['change_ordinary']+r['change_candidate']
                np.testing.assert_allclose(r['held_pp'],r['held_net']/819.2,atol=1e-10)
            avg = lambda key: np.mean([r[key] for r in sub]) / 204.8
            effect = lambda k: metrics[k+'_'+code]['macro']['pp']
            a,b,c = effect('base'),effect('gap'),np.mean([r['held_pp'] for r in sub])
            x,y = effect('ordinary'),effect('method')
            np.testing.assert_allclose([a,b,x,y,a-b],[avg('initial_net'),avg('net'),
                    avg('change_ordinary'),avg('change_candidate'), x+y],atol=1.e-10)
            rows.append([a,b,c,x,y])
    return np.asarray(rows)


def plot(base,dest,zh=False):
    def tr(a,b):
        return b if zh else a
    mpl.rcParams.update({'font.family':tr('DejaVu Sans','Noto Sans CJK JP'),'font.size':11})
    ink,sub,line,blue,hot,green='#122c42','#476277','#d8e3eb','#3461a4','#b94c24','#007b78'
    data = values(base)
    tags = tr(['Periodic split','Reset history','Per-action split','Lower copy limit'],
              ['定期分裂取均值','近期失败抽初态','逐步分裂','降低重复优先级和名额'])
    fig = plt.figure(figsize=(13.4,7.8),facecolor='white')
    def put(x,y,s,c=ink,w='normal',size=11,ha='left'):
        fig.text(x,y,s,fontsize=size,color=c,weight=w,va='center',ha=ha)
    put(.035,.95,tr('How much changes when we retrain on different seeds?',
                      '换训练种子后，筛选优势还剩多少？'),w='bold',size=20)
    put(.035,.895,tr('Five tasks, equal weight. All changes are percentage points. Each row uses its own matched host.',
                      '五任务平均成功率，单位为百分点。每行都在同一台机器上比较。'),sub)
    put(.035,.812,tr('Candidate minus ordinary PPO','候选方法减普通 PPO'),w='bold',size=14)
    titles = tr(['Original pair on dev','New pairs on dev','New pairs on fresh data'],
                ['原种子，筛选库','新种子，筛选库','新种子，独立测试库'])
    for col, color in enumerate([blue,green,hot]):
        center=.335+.25*col
        put(center,.75,titles[col],c=color,w='bold',ha='center')
        fig.add_artist(mpl.lines.Line2D([center,center],[.429,.719],transform=fig.transFigure,
                                      color=line,linewidth=1.4,zorder=0))
        limit=max(.12,np.max(np.abs(data[:,:3])))
        for i in range(4):
            y=.677-.071*i
            if not col:
                put(.035,y,tags[i],size=11)
            v=data[i,col]
            length=.069*v/limit
            fig.add_artist(mpl.patches.Rectangle((center,y-.011),length,.022,
                                               transform=fig.transFigure,fc=color,ec='none'))
            sign=1 if v>=0 else -1
            put(center+length+sign*.008,y,f'{v:+.3f}',color,w='bold',size=10,
                ha='left' if sign>0 else 'right')
    put(.035,.374,tr('Change in the lead on the development table',
                     '只看同一筛选库，原优势减去新优势'),w='bold',size=13)
    labels=tr(['Ordinary, new − original','Candidate, original − new','Sum'],
              ['普通组提升（新减原）','候选组回落（原减新）','合计'])
    for j, label in enumerate(labels):
        put(.335+.25*j,.319,label,sub,size=10,ha='center')
    for i,(a,b,_,x,y) in enumerate(data):
        h=.274-i*.043
        put(.035,h,tags[i],size=10)
        for j,z in enumerate((x,y,a-b)):
            put(.335+.25*j,h,f'{z:+.3f}',size=11,ha='center',w='bold' if j==2 else 'normal')
    put(.035,.079,tr('Two new pairs per method. Each model ran 20,480 trials on the development table and 81,920 on the fresh tables.',
            '每种方法有两对新训练，取两对平均。每个模型在筛选库测 20,480 局，在独立测试库共测 81,920 局。'),sub,size=10)
    put(.035,.038,tr('The middle column is a retrospective check. Only the right column comes from the locked independent tests.',
            '中列是事后回测。最右列保留原先的独立复核结果。按未舍入数值计算，分项相加可能有尾差。'),sub,size=10)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--zh',action='store_true')
    args=p.parse_args()
    plot(args.source,args.dest,args.zh)
