"""Actual stored surface probes versus clipped triangle projections. Dimensions in millimetres."""
from pathlib import Path
import sys,json,numpy as np,torch
from shapely import union_all
from shapely.geometry import box,Point
from shapely.plotting import patch_from_polygon
from case_coverage import inputs,coords
from case_accept_check import clip
from case_cut_plot import font,INK,SLATE,BASE,HAND,GEAR,BAD,plt,Rectangle,Polygon

L=6
BLUE='#d8ebf9'
JADE='#a1dfc9'
GOLD='#ffd281'
ROSE='#e76c80'


def crop(tri,h):
    slab=h[0]-.5
    lo,hi=np.array([-slab,-h[1]-L,h[2]-L]),np.array([slab,-h[1]+L,h[2]+L])
    keep=(tri.max(1)>=lo).all(1)&(tri.min(1)<=hi).all(1)
    group=[]
    for t in tri[keep]:
        for j,e in enumerate(np.eye(3)):
            t=clip(clip(t,e,hi[j]),-e,-lo[j])
        if len(t)<3:
            continue
        poly=Polygon(t[:,1:]*[1,-1]+h[1:])
        if poly.area>1.e-12:
            group.append(poly.convex_hull)
    return union_all(group,grid_size=1.e-8)


def graph(root,lab,out):
    seen,ge,samp,_,_=inputs(root,lab)
    src=json.loads(Path(__file__).with_name("caseCoverage119.json").read_bytes())['rows']
    fig=plt.figure(figsize=(12,8.3),facecolor='white')
    def note(x,y,s,fs=12,c=INK,b=False):
        fig.text(x,y,s,color=c,fontproperties=font(fs,b),va='center')
    note(.043,.949,'两处大齿轮初态，复位抽查点都错过了深处的相交',20,INK,True)
    note(.043,.887,'每个齿轮检查 256 个点。红色区域已有表面深入指垫超过 0.5 毫米，区域内的抽查点均为 0 个。',12.5,SLATE)
    for x,txt,color in [(.046,'指垫',BLUE),(.156,'齿轮表面',JADE),(.292,'相交',GOLD),(.399,'深入超过 0.5 毫米',ROSE)]:
        fig.add_artist(Rectangle((x,.815),.021,.018,facecolor=color,edgecolor=SLATE,linewidth=.5,transform=fig.transFigure))
        note(x+.028,.825,txt,11)
    for x,m,c,txt in [(.600,'o',INK,'抽查点'),(.727,'*',BAD,'最深处'),(.844,'o',HAND,'最深抽查点')]:
        fig.add_artist(plt.Line2D([x],[.824],transform=fig.transFigure,ls='',marker=m,
                       markersize=13 if m=='*' else 9 if c==HAND else 6,markeredgewidth=1.5,
                       markeredgecolor=c,markerfacecolor='none' if c==HAND else c))
        note(x+.016,.825,txt,11)
    for i,(k,(s,j)) in enumerate(seen.items()):
        sec=f'R{k:02d}'
        stat=src[sec]
        a,t,h,p=coords(s,ge,samp,j)
        poly=crop(t,h)
        p0=box(0,0,L,L)
        p1=box(.5,.5,L,L)
        mask=(np.abs(a[:,0])<h[0]-.5)&(np.abs(a[:,1]+h[1])<L)&(np.abs(h[2]-a[:,2])<L)
        yz=lambda u:u[...,1:]*[1,-1]+h[1:]
        pts=yz(a[mask])
        deep=yz(p)
        q=yz(np.array(stat['q']))
        assert np.allclose(p,stat['p']) and all(not p1.contains(Point(u)) for u in pts)
        assert poly.buffer(.0001).contains(Point(deep)) and p1.contains(Point(deep))
        assert min(np.linalg.norm(pts-q,axis=1))<.0001 and len(pts)==[8,11][i]
        x=.067+i*.473
        ax=fig.add_axes([x,.185,.393,.512])
        side='右' if j else '左'
        note(x,.753,f'{sec}   {side}指垫边角',14,INK,True)
        note(x+.207,.751,f'局部可见 {len(pts)} / 256 点',11,SLATE)
        ax.set_facecolor('#f9fbfd')
        for shape,col,line in [(p0,BLUE,HAND),(poly,JADE,GEAR),(poly&p0,GOLD,BASE),(poly&p1,ROSE,BAD)]:
            ax.add_patch(patch_from_polygon(shape,facecolor=col,edgecolor=line,lw=1.05))
        ax.plot([0,0,L],[L,0,0],lw=1.25,color=HAND)
        ax.plot([.5,.5,L],[L,.5,.5],lw=1.25,ls='--',color=BAD)
        ax.scatter(*pts.T,s=37,c=INK,clip_on=False,edgecolors='white',linewidths=.8,zorder=4)
        ax.scatter(*q,s=155,fc='none',ec=HAND,linewidths=1.75,zorder=5)
        ax.scatter(*deep,s=255,marker='*',c=BAD,ec='white',lw=1,zorder=5)
        ax.text(4.98,5.1,'指垫',color=HAND,fontproperties=font(12,True),ha='right')
        ax.text(-5.1,-4.95,'齿轮',color=GEAR,fontproperties=font(12,True))
        ax.set(xlim=(-L,L),ylim=(-L,L),aspect='equal')
        ax.tick_params(colors=SLATE,labelsize=10)
        for sp in ax.spines.values():
            sp.set_color('#9ab2c4')
        how='在外' if stat['inside']<0 else '深入'
        note(x,.115,f"表面最深 {stat['exact']:.3f} 毫米",11.5,BAD,True)
        note(x+.185,.115,f"抽查最深点{how} {abs(stat['inside']):.3f} 毫米",11.5,HAND,True)
    note(.045,.050,'坐标原点为指垫角，单位为毫米。沿厚度方向去掉两端各 0.5 毫米后作正投影，平面上相邻的点在厚度方向可能相隔较远。',10.7,SLATE)
    fig.savefig(out,dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(1)
    graph(*map(Path,sys.argv[1:]))
