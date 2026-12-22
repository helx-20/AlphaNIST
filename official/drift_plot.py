"""Frozen-policy replay and opportunities to select natural safety failures."""
import argparse
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

POINTS=(53000,54000,59000)


def values(data):
    rates=[]
    for it,(replay,hits) in zip(POINTS,data,strict=True):
        cfg=replay['config']
        assert cfg['it']==hits['it']==it and cfg['sha']==hits['policy']
        assert replay['sources']==hits['source'] and cfg['score_sha']['equal']==hits['classifier']
        assert cfg['panel']==data[0][0]['config']['panel'] and hits['classifier']==data[0][1]['classifier']
        assert replay['original_signature']==data[0][0]['original_signature']
        sides=[replay['arms'][s] for s in ('uniform','equal')]
        assert sides[0]['continuations']==sides[1]['continuations']
        freq=[1.e4*a['safety']['count']/a['steps'] for a in sides]
        ratio=replay['by_time']['ratios']['equal_over_uniform']['safety_per_step']
        assert abs(freq[1]/freq[0]-ratio['ratio'])<1.e-9 and ratio['empty_draws']==0
        n=hits['base']['safety']['count']
        assert n>0 and hits['first']==352 and hits['last']==1112
        num=[hits['rules'][s]['within5']['safety']['count'] for s in ('rank','score_issued')]
        assert all(0<=v<=n for v in num)
        rates.append((freq[:],ratio,n,num))
    return rates


def draw(data,dest,zh=False,*,preview=False):
    rates=values(data)
    def label(en,cn):
        return cn if zh else en
    ink,slate,teal,blue,grid='#172d39','#546b79','#087663','#2d6398','#d7e2e6'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans',
                         'font.size':11,'text.color':ink,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(13,6.5),facecolor='white')
    def put(x,y,txt,**kw):
        fig.text(x,y,txt,va='center',**kw)
    def panel(x,y,width,height,xlim):
        ax=fig.add_axes([x,y,width,height])
        ax.set_xlim(*xlim)
        ax.set_ylim(-.5,2.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=5,colors=slate,labelsize=10)
        ax.grid(axis='x',color=grid,lw=.8,zorder=0)
        ax.set_axisbelow(True)
        return ax
    put(.035,.927,label('Does the same risk score keep finding safety failures?',
                        '策略继续训练后，同一个风险模型还能找到安全失败吗？'),weight='bold',fontsize=21)
    put(.035,.857,label('The same classifier, initial catalog and random seeds are used throughout. The policies visit different states.',
                        '固定分类器、诊断初态库和随机种子。三个策略分别随机执行，轨迹会分化。'),color=slate,fontsize=11)
    put(.035,.754,label('Frozen policy','冻结策略'),weight='bold')
    put(.154,.754,label('New continuations','重新独立续跑'),weight='bold',fontsize=13)
    put(.154,.699,label('Safety failures per 10,000 actions','每万步安全失败次数'),color=slate,fontsize=10)
    put(.458,.754,label('Ranked / uniform','排名组相对均匀组'),weight='bold',fontsize=13)
    put(.458,.699,label('Ratio and 95% interval','密度比及 95% 区间'),color=slate,fontsize=10)
    put(.711,.754,label('Natural trajectory coverage','原轨迹上的覆盖率'),weight='bold',fontsize=13)
    put(.711,.699,label('Selected in the final five actions','安全失败前五步内选中过的占比'),color=slate,fontsize=10)
    low=.322
    height=.325
    max_count=max(max(v[0]) for v in rates)
    max_ratio=max(max(v[1]['interval'][1],v[1]['ratio']) for v in rates)
    a=panel(.154,low,.255,height,(0,1.28*max_count))
    b=panel(.458,low,.163,height,(0,max(1,max_ratio)*1.1))
    c=panel(.711,low,.249,height,(0,1.2))
    c.set_xticks([0,.25,.5,.75,1.],['0','25%','50%','75%','100%'])
    b.axvline(1,color=slate,lw=1.3,ls='--')
    for ax in (a,b):
        ax.locator_params(axis='x',nbins=4)
    for j,(freq,ratio,n,num) in enumerate(rates):
        y=2-j
        yy=low+height*((y+.5)/3)
        put(.035,yy+.012,f'{POINTS[j]:,}',fontsize=13,weight='bold')
        put(.035,yy-.021,label(f'Right, n = {n}',f'右图共 {n} 局'),color=slate,fontsize=9.5)
        for idx,h in enumerate((.145,-.145)):
            color=(slate,teal)[idx]
            a.barh(y+h,freq[idx],height=.22,color=color)
            a.annotate(f'{freq[idx]:.2f}',(freq[idx],y+h),xytext=(5,0),textcoords='offset points',
                       ha='left',va='center',fontsize=10,weight='bold',color=color)
            fraction=num[idx]/n
            color=(teal,blue)[idx]
            c.barh(y+h,fraction,height=.22,color=color)
            c.annotate(f'{fraction:.1%}',(fraction,y+h),xytext=(5,0),textcoords='offset points',
                       ha='left',va='center',fontsize=10,weight='bold',color=color)
        x0,x1=ratio['interval']
        b.hlines(y,x0,x1,color=teal,lw=2.4)
        b.vlines([x0,x1],y-.09,y+.09,color=teal,lw=1.4)
        b.scatter([ratio['ratio']],[y],s=75,c=teal,edgecolor='white',lw=1,zorder=3)
        put(.675,yy,f"{ratio['ratio']:.2f}×",ha='right',color=teal,weight='bold',fontsize=12)
    for x,color,txt in [(.154,slate,label('Uniform','均匀选取')),
                        (.265,teal,label('Ranked every 8 actions','每 8 步按排名')),
                        (.711,teal,label('Ranked','按排名')),
                        (.811,blue,label('Score every action','每步按分数'))]:
        fig.add_artist(mpl.patches.Rectangle((x,.214),.012,.016,transform=fig.transFigure,fc=color))
        put(x+.019,.222,txt,fontsize=10)
    put(.035,.130,label('Left and center use fresh stochastic continuations. Intervals resample 12 blocks of eight inspection times within each policy.',
                        '左、中两列来自重新续跑。每个策略有 12 个时间块，每块含 8 个检查时点，按块配对重抽。'),color=slate,fontsize=10.4)
    put(.035,.076,label('Right uses all safety failures on the original trajectories, including first actions. It ignores effects of earlier splits on later states and room.',
                        '右列分母包含首步即失败的开局。仅按原轨迹估计，未计入较早的分裂对后续状态、路径上限和名额的影响。'),color=slate,fontsize=10.4)
    if preview:
        put(.965,.927,'TEST DATA',ha='right',color='#a43919')
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('image',type=Path)
    parser.add_argument('--zh',action='store_true')
    args=parser.parse_args()
    data=[[json.loads((args.folder/f'{key}{v}.json').read_text())
           for key in ('drift','driftHits')] for v in POINTS]
    draw(data,args.image,args.zh)
