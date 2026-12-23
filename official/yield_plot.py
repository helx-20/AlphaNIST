"""Relate raw failure counts at equal budget to observed gains on the fixed suite."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter

from development_table import GRIDS


ROOT=Path(__file__).parent
INK='#172B40'
SOFT='#42586D'
GRID='#DBE3E9'
STYLE={'control':('o','#006F7C','改变开局分布'),'tree':('s','#C05122','分裂进行中的环境')}


def marks(data):
    rows=[]
    seen=set()
    for d in data['rows']:
        if d['archive']:
            continue
        code=d['name']
        rank=GRIDS[str(d['wave'])].index(code)
        assert code not in seen
        seen.add(code)
        ref=data['controls'][d['machine']]['total']
        assert ref['steps']==d['total']['steps']==262144000
        x=100*(d['total']['failed']/ref['failed']-1.)
        assert abs(x-100*(d['relative_failures']-1))<1.e-10
        pp=d['macro']['pp']
        assert abs(pp-d['net']/1024.)<1.e-10
        rows.append(dict(method=code,arm=d['arm'],wave=d['wave'],position=rank,
                         x=x,y=pp,bounds=d['macro']['interval'],net=d['net']))
    return sorted(rows,key=lambda r:(-r['net'],r['wave'],r['position']))


def number(x,pos):
    if abs(x)<1.e-9:
        return '0'
    return f'{x:+.2f}'


def plot(data,dest):
    rows=marks(data)
    assert len(rows)>=8
    top=rows[:8]
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':INK,
                         'axes.unicode_minus':False,'xtick.color':SOFT,'ytick.color':SOFT})
    fig=plt.figure(figsize=(14.5,7.5),facecolor='white')
    put=fig.text
    put(.048,.913,'等步数下的训练失败样本与终点成功率',size=21,weight='bold')
    put(.048,.855,f"{len(rows)} 个候选各训练一次，每组 262,144,000 个环境步。增幅均以同机普通 PPO 为基准，历史补测另列。",
        color=SOFT,size=12)
    put(.048,.752,'所有候选',size=14,weight='bold')
    for j,(key,(marker,c,lab)) in enumerate(STYLE.items()):
        x=.162+j*.153
        fig.add_artist(Line2D([x],[.764],transform=fig.transFigure,marker=marker,
                              linestyle='',color=c,markersize=7))
        put(x+.011,.755,lab,color=SOFT,size=10.5)
    put(.558,.752,'净增成功局数前八名',size=14,weight='bold')
    put(.956,.755,'净增局数',ha='right',size=10.5,color=SOFT)
    left=fig.add_axes([.098,.283,.354,.393])
    right=fig.add_axes([.704,.283,.19,.393])
    for a in (left,right):
        for spine in a.spines.values():
            spine.set_visible(False)
        a.tick_params(length=0,pad=8,labelsize=10.5)
        a.set_axisbelow(True)
    left.grid(color=GRID,lw=.7)
    left.axhline(0,color='#8295A4',lw=1.1)
    left.axvline(0,color='#8295A4',lw=1.1)
    left.set_xlim(min(-5,min(r['x'] for r in rows)-5),max(105,max(r['x'] for r in rows)+5))
    lim=max(.10,max(abs(r['y']) for r in rows)*1.22)
    left.set_ylim(-lim,lim)
    left.xaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
    left.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.0f}%'))
    left.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
    left.yaxis.set_major_formatter(FuncFormatter(number))
    left.set_xlabel('训练中原始失败数的变化',color=SOFT,labelpad=11)
    left.set_ylabel('评测成功率增益（百分点）',color=SOFT,labelpad=7)
    for row in reversed(rows):
        m,c,_=STYLE[row['arm']]
        left.scatter(row['x'],row['y'],s=87,marker=m,c=c,edgecolors='white',linewidths=.95,alpha=.89,zorder=4)
    v=top[0]
    left.scatter(v['x'],v['y'],s=204,facecolor='none',edgecolors=INK,linewidths=1.25,zorder=5)
    right.axvline(0,color='#8295A4',lw=1.1)
    right.xaxis.grid(color=GRID,lw=.7)
    lo=min(0.,min(r['bounds'][0] for r in top))
    hi=max(0.,max(r['bounds'][1] for r in top))
    right.set_xlim(lo-.012,hi+.012)
    right.set_ylim(-.5,len(top)-.5)
    right.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
    right.xaxis.set_major_formatter(FuncFormatter(number))
    right.set_yticks([])
    right.set_xlabel('评测成功率增益及 95% 区间（百分点）',color=SOFT,labelpad=11)
    for j,row in enumerate(top):
        m,c,_=STYLE[row['arm']]
        k=len(top)-1-j
        x=row['y']
        a,b=row['bounds']
        right.plot([a,b],[k,k],color=c,lw=2.3,solid_capstyle='round',zorder=3)
        right.plot(x,k,marker=m,ms=7.6,color=c,markeredgecolor='white',markeredgewidth=.85,zorder=4)
        fy=.283+.393*(k+.5)/len(top)
        weight='bold' if not j else 'normal'
        put(.558,fy,f"{row['wave']:02d}",color=SOFT,size=10,va='center')
        put(.585,fy,row['method'],color=INK,size=11,weight=weight,va='center')
        put(.956,fy,f"{row['net']:+d}",color=c,size=11.5,weight='bold',ha='right',va='center')
    fig.add_artist(Line2D([.048,.956],[.15,.15],color=GRID,lw=1.,transform=fig.transFigure))
    put(.048,.097,'左图圆环标出本次排名第一的配置。分裂会让同一开局产生多条失败路径，左图计入所有路径。',size=10.7,color=SOFT)
    put(.048,.051,'每个终点评测 102,400 局，五任务等权。区间按同一初态槽配对重抽，未计入重复筛选和重新训练的波动。',size=10.7,color=SOFT)
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(json.loads((ROOT/'yield53.json').read_bytes()),Path(sys.argv[1]))
