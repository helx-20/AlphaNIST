"""Draw data-derived collision sections, before action, through two identified witness points."""
from pathlib import Path
import json,sys,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from shapely.geometry import Polygon
from case_cut import read

INK='#193347'
SLATE='#455d71'
HAND='#176499'
GEAR='#006c64'
BASE='#b2650b'
BAD='#a91d3b'
SOFT='#deebf2'
def font(size,bold=False):
    return fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size=size)


def draw(pairs,dest):
    fig=plt.figure(figsize=(12,7.4),facecolor='white')
    def line(x,y,w,fs=12,c=INK,emph=False):
        fig.text(x,y,w,fontproperties=font(fs,emph),color=c,va='center')
    line(.042,.937,'两处初态中，指垫同时嵌入齿轮和固定座',21,INK,True)
    line(.042,.876,'按原始关节位置和碰撞网格还原。每个剖面穿过同一块指垫里的两个标记点。',12.5,SLATE)
    for k,(x,name,fill,edge) in enumerate([(.045,'指垫','#cce2f2',HAND),(.203,'活动齿轮','#94d7c4',GEAR),
                                           (.384,'固定座','#f6cf8d',BASE),(.53,'指垫与零件重叠','#fb96ac',BAD)]):
        fig.add_artist(Rectangle((x,.801),.022,.021,facecolor=fill,edgecolor=edge,lw=1.2,transform=fig.transFigure))
        line(x+.029,.812,name,11.5)
    for n,((paths,w),name) in enumerate(zip(pairs,['02　右侧指垫  ·  405 次均首步超力','06　左侧指垫  ·  324 次均首步超力'],strict=True)):
        start=.042+.477*n
        ax=fig.add_axes((start,.177,.441,.52))
        ax.set_facecolor('#f4f8fa')
        ax.set_aspect('equal')
        ax.set_xlim(-21,21)
        ax.set_ylim(-12.0,18.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        line(start,.741,name,13.5,INK,True)
        pad=Polygon(paths[2][0])
        assert pad.is_valid
        ax.fill(*pad.exterior.xy,facecolor='#cce2f2',edgecolor=HAND,lw=1.5)
        for i,(k,col,fill) in enumerate(zip(paths[:2],[GEAR,BASE],['#94d7c4','#f6cf8d'])):
            for v in k:
                part=Polygon(v)
                assert part.is_valid
                ax.fill(*v.T,facecolor=fill,edgecolor=col,lw=1.3)
                common=pad.intersection(part)
                for x in getattr(common,'geoms',[common]):
                    if x.is_empty or x.area<.0001: continue
                    ax.fill(*x.exterior.xy,facecolor='#fb96ac',edgecolor=BAD,lw=1.3)
            loc,d=w[i]
            p=((-18,8) if n==0 else (-18,4)) if i==0 else (12,13)
            ax.plot(*loc,'o',color=BAD,markersize=6,markeredgecolor='white',markeredgewidth=.9,zorder=8)
            ax.annotate(f'{d:.2f} 毫米',xy=loc,xytext=p,ha='left' if i==0 else 'center',
                        va='center',color=BAD,fontproperties=font(12,True),
                        arrowprops=dict(arrowstyle='-',lw=1.1,color=BAD,shrinkA=4,shrinkB=3),
                        bbox=dict(boxstyle='round,pad=.22',fc='white',ec='none',alpha=.96))
        ax.plot([-18.5,-13.5],[16.4,16.4],lw=2,c=SLATE)
        ax.text(-16,14.5,'5 毫米',ha='center',color=SLATE,fontproperties=font(10))
    line(.042,.114,'标注为零件表面上的点到指垫最近面的距离。它可以证明几何相交，不能直接推算接触力或判定无解。',11.5,SLATE)
    line(.042,.059,'竖直剖面绕两标记点的连线旋转 40°，剖面只显示局部。编号沿用原件核查表。',11,SLATE)
    fig.savefig(dest,dpi=148)
    plt.close(fig)


if __name__=='__main__':
    rt,lab,dest=map(Path,sys.argv[1:])
    draw(read(rt,lab),dest)
