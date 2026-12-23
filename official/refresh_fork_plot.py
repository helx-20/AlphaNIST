"""Plot the observed behavior of the live splitter using complete birth cohorts."""
from pathlib import Path
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from state_risk import digest


ROOT=Path(__file__).parent
INK='#172B40'
SOFT='#455E73'
GRID='#DFE6EB'
FIX='#455E73'
NEW='#007974'
EXTRA='#B65722'
ARMS=('fixed','fresh')
WINDOWS=('pre','first','second')


def values(data):
    assert data['source']==digest(ROOT/'refreshTraining54.json')
    arms=data['arms']
    v=np.empty((2,3))
    counts=[]
    for i,name in enumerate(ARMS):
        for j,k in enumerate(WINDOWS):
            q=arms[name][k]['total']
            v[i,j]=100*q['safety']['starts']/q['selected']
            assert abs(100*q['safety']['hit_rate']-v[i,j])<1.e-10
        post=arms[name]['post']
        assert (post['first_born'],post['last_born'])==(32000,159650)
        r=post['total']['safety']
        part=[r['starts'],r['outside_paths'],r['additional_paths']]
        assert sum(part)==r['paths']+r['outside_paths']
        counts.append(part)
    return v,np.array(counts)


def plot(v,counts,path):
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':INK,
                         'axes.unicode_minus':False,'xtick.color':SOFT,'ytick.color':SOFT})
    fig=plt.figure(figsize=(14.6,6.75),facecolor='white')
    put=fig.text
    put(.045,.89,'更新分类器后，分裂选中了更多会出现安全失败的开局',size=20,weight='bold')
    put(.045,.827,'每次重置算一次开局。只统计在各时段内有足够时间走完 350 步的开局，同一开局的后代可以有不同结局。',
        color=SOFT,size=11.8)
    put(.045,.73,'入选开局中，至少一条路径安全失败的比例',size=13,weight='bold')
    put(.51,.73,'55,000 至 59,000 次更新期间的安全失败路径数',size=13,weight='bold')
    labels=['冻结分类器','更新分类器']
    for i,(c,n) in enumerate(zip([FIX,NEW],labels)):
        pos=.052+i*.125
        fig.add_artist(Line2D([pos],[.671],marker='o' if not i else 's',markersize=7,
                              linestyle='',color=c,transform=fig.transFigure))
        put(pos+.012,.659,n,color=c,size=10.8)
    for x,c,s in zip([.51,.633,.775],[NEW,'#CCDCE7',EXTRA],
                     ['入选开局各 1 条','未分裂开局各 1 条','同源额外失败路径']):
        fig.add_artist(Rectangle((x,.659),.010,.022,transform=fig.transFigure,color=c,lw=0))
        put(x+.015,.658,s,color=SOFT,size=10.4)
    a=fig.add_axes([.165,.243,.277,.353])
    b=fig.add_axes([.595,.243,.355,.353])
    for ax in (a,b):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0,pad=8,labelsize=10.6)
        ax.set_axisbelow(True)
    a.set_xlim(5,7.25)
    a.grid(axis='x',color=GRID,lw=.9)
    a.set_xticks([5,5.5,6,6.5,7],['5%','5.5%','6%','6.5%','7%'])
    a.set_ylim(-.52,2.52)
    a.set_yticks([2,1,0],['54,000 – 55,000','55,000 – 57,000','57,000 – 59,000'])
    for i in range(3):
        y=2-i
        a.plot(v[:,i],[y,y],color='#95A9B6',lw=2.1,zorder=2)
        for j,(c,m) in enumerate(zip([FIX,NEW],['o','s'])):
            a.scatter(v[j,i],y,s=69,marker=m,c=c,edgecolor='white',lw=.9,zorder=3)
            side=1 if v[j,i]>v[1-j,i] else -1
            a.text(v[j,i]+.076*side,y,f'{v[j,i]:.2f}%',color=c,ha='left' if side>0 else 'right',
                   va='center',size=10.7,weight='bold')
    b.set_ylim(-.65,1.65)
    b.set_xticks([])
    b.set_yticks([1,0],labels)
    b.set_xlim(0,max(counts.sum(1))*1.005)
    for i,row in enumerate(counts):
        y=1-i
        start=0
        for amount,c,tc in zip(row,[NEW,'#CCDCE7',EXTRA],['white',INK,'white']):
            b.barh(y,amount,height=.405,left=start,color=c)
            b.text(start+amount/2,y,f'{amount:,}',ha='center',va='center',color=tc,weight='bold',size=10.8)
            start+=amount
        b.text(0,y+.30,f'共 {sum(row):,} 条',ha='left',va='bottom',size=10.7,color=SOFT)
    diff=counts[1]-counts[0]
    put(.045,.105,'右图按开局时间合并后重新计数。',size=11.2,weight='bold')
    put(.045,.056,f'更新版在入选开局中多命中 {diff[0]:,} 次，未分裂开局的安全失败少 {abs(diff[1]):,} 次。'
        f'合计少 {abs(sum(diff[:2])):,} 次安全失败开局，同源额外失败路径多 {diff[2]:,} 条。',color=SOFT,size=11.1)
    fig.savefig(path,dpi=135,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    q=json.loads((ROOT/'refreshForks54.json').read_bytes())
    plot(*values(q),Path(sys.argv[1]))
