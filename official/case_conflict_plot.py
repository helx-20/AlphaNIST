"""Section of the two collision meshes and first-step force ranges in the arm intervention."""
from case_conflict import pick,parts,audit,geometry,HERE
from case_cut_plot import font,INK,SLATE,BASE,HAND,GEAR,BAD,plt,Rectangle,Polygon
from pathlib import Path
import numpy as np
import torch,json,sys


def paths(bodies,checks):
    items=np.array([checks[k]['p'] for k in ['gear_in_base','base_in_gear']])
    p,q=items
    origin=(p+q)/2
    d=q-p
    d[2]=0.
    d/=np.linalg.norm(d)
    normal=np.cross(d,[0.,0.,1.])
    screen=np.stack([d,[0.,0.,1.]],1)
    out=[]
    for obj in bodies:
        cross=obj.section(plane_normal=normal,plane_origin=origin)
        loops=[]
        for r in cross.discrete:
            assert np.linalg.norm(r[0]-r[-1])<1.e-6
            part=Polygon((r-origin)@screen)
            assert part.is_valid
            loops.append(part)
        assert len(loops)
        out.append(loops)
    return out,(items-origin)@screen


def plot(root,lab,dest):
    torch.set_num_threads(1)
    checks=json.loads((HERE/'caseConflict119.json').read_bytes())['rows']['T05']
    force=json.loads((HERE/'caseLift119.json').read_bytes())
    cases,_=pick(root)
    s=cases['T05']
    ge=geometry(lab)
    obs=audit(s,ge)
    for k in ('gear_in_base','base_in_gear'):
        np.testing.assert_allclose(obs[k]['p'],checks[k]['p'],atol=1.e-6,rtol=0.)
    loops,xy=paths(parts(s,ge),checks)
    fig=plt.figure(figsize=(12,6.5),facecolor='white')
    def line(x,y,w,fs=12,c=INK,b=False):
        fig.text(x,y,w,fontproperties=font(fs,b),color=c,va='center')
    line(.043,.926,'移开手臂后，训练初态 T05 仍然超力',21,INK,True)
    line(.043,.851,'两件零件初始速度均为零。下面是出动作前的碰撞模型剖面，切面同时穿过两个已核实的点。',12,SLATE)
    for x,name,fill,edge in [(.045,'齿轮','#94d7c4',GEAR),(.156,'固定座','#f6cf8d',BASE),(.292,'重叠区域','#fb96ac',BAD)]:
        fig.add_artist(Rectangle((x,.752),.022,.022,facecolor=fill,edgecolor=edge,lw=1.2,transform=fig.transFigure))
        line(x+.029,.763,name,11)
    ax=fig.add_axes((.043,.195,.44,.497))
    ax.set_aspect('equal')
    ax.set_xlim(-20,20)
    ax.set_ylim(-12,12)
    ax.set_facecolor('#f2f6f9')
    ax.set_xticks([])
    ax.set_yticks([])
    for a in ax.spines.values():a.set_visible(False)
    for rings,fill,col in zip(loops,('#94d7c4','#f6cf8d'),(GEAR,BASE)):
        for p in rings:
            ax.fill(*p.exterior.xy,facecolor=fill,edgecolor=col,lw=1.3)
    for p in loops[0]:
        for q in loops[1]:
            common=p.intersection(q)
            for r in getattr(common,'geoms',[common]):
                if r.is_empty or r.area<.00001:continue
                ax.fill(*r.exterior.xy,facecolor='#fb96ac',edgecolor=BAD,lw=1.15)
    for k,u,label,j in zip(['gear_in_base','base_in_gear'],xy,['齿轮表面','固定座表面'],[(-10.,-8.),(11.,8.)]):
        d=checks[k]['depth']
        ax.plot(*u,'o',c=BAD,markersize=7,markeredgecolor='white',markeredgewidth=1,zorder=8)
        ax.annotate(label+f'　{d:.2f} 毫米',xy=u,xytext=j,ha='center',va='center',color=BAD,
             fontproperties=font(11,True),arrowprops=dict(arrowstyle='-',color=BAD,lw=1),
             bbox=dict(boxstyle='round,pad=.24',fc='white',ec='none'))
    ax.plot([-18,-13],[9,9],color=SLATE,lw=2)
    ax.text(-15.5,7.2,'5 毫米',ha='center',fontproperties=font(10),color=SLATE)
    line(.53,.763,'第一步接触力范围（牛顿）',13.5,INK,True)
    panel=fig.add_axes((.641,.235,.295,.45))
    panel.set_xlim(0,320)
    panel.set_ylim(-.5,7.15)
    panel.axvline(50,ls='--',color=BAD,lw=1)
    panel.text(50,6.76,'50 N 阈值',ha='center',color=BAD,fontproperties=font(10))
    panel.set_yticks([])
    panel.set_xticks([0,100,200,300])
    panel.tick_params(axis='x',length=0,labelsize=10,labelcolor=SLATE)
    for a in panel.spines.values():a.set_visible(False)
    panel.grid(axis='x',lw=.7,color='#dde4e9')
    ev=[r for r in force['evaluation']['rows'] if r['case']]
    for off,data,name in [(0,[force['training']['rows']['T05']],'训练 T05'),(4,ev,'评测 02 和 06')]:
        for j,label in enumerate(['原臂位','移开','放回']):
            lo=min(t['low'][j] for t in data)
            hi=max(t['peak'][j] for t in data)
            y=6-j-off
            c=BAD if lo>50 else GEAR
            panel.plot([lo,hi],[y,y],color=c,solid_capstyle='round',lw=7,clip_on=False)
            if hi<1.:panel.plot([hi],[y],'o',markersize=7,c=c,clip_on=False)
            panel.text(-17,y,label,va='center',ha='right',color=SLATE,fontproperties=font(11))
            if j==0:
                panel.text(-17,y+.65,name,ha='right',va='center',fontproperties=font(11,True),color=INK)
            panel.text(hi+65 if hi<50 else lo-12,y,f'{lo:.2f}–{hi:.2f}' if hi<50 else f'{lo:.0f}–{hi:.0f}',
                ha='left' if hi<50 else 'right',va='center',color=c,fontproperties=font(11,True))
    line(.043,.116,'毫米数标示各点到另一物体表面的最短距离，不能相加。右图每种臂位各测 T05 四次、两个评测初态合计十八次。',10.6,SLATE)
    line(.043,.058,'只改变七个手臂关节的起始位置。工件、固定座、初始指间距与松合爪指令保持配对。仅供核查。',10.6,SLATE)
    fig.savefig(dest,dpi=140)
    plt.close(fig)


if __name__=='__main__':
    plot(*map(Path,sys.argv[1:]))
