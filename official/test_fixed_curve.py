"""Layout tests use arbitrary synthetic counts, never the registered rollout files."""
from copy import deepcopy
import sys
import numpy as np

from fixed_curve import graph,table,AGES,TAGS,label,plt
from test_fixed_note import calc
from fixed_stats import family,SEED,REPS,SIZES


def fixture():
    base=np.array([101233,101018,101408,101250,101021,101240,101365,101200])
    gap=np.array([-108,32,37,-56,142,-15,116,0])
    totals={label(m,a):dict(success=int(v)) for m,vec in zip(TAGS,[base,base+gap],strict=True)
            for a,v in zip(AGES,vec,strict=True)}
    pairs={str(a):dict(clean=dict(net=int(g))) for a,g in zip(AGES,gap,strict=True)}
    v=np.random.default_rng(5931).normal(size=(REPS,8))*.046
    return dict(ages=list(AGES),settings=dict(selected='slot'),totals=totals,pairs=pairs,
                stats=dict(seed=SEED,reps=REPS,clusters=SIZES,**family(gap/1024.,v+gap/1024.)))


def layout(x):
    mode,y,e=table(x)
    assert mode=='逐槽' and e.shape==(11,3)
    fig=graph(mode,y,e)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        for artist in [*ax.texts,*ax.get_xticklabels(),*ax.get_yticklabels()]:
            box=artist.get_window_extent(renderer)
            if artist.get_visible() and artist.get_text() and ax.bbox.containsy((box.y0+box.y1)/2):
                assert 0.<=box.x0<=box.x1<=fig.bbox.x1 and 0.<=box.y0<=box.y1<=fig.bbox.y1
    for z in fig.texts:
        b=z.get_window_extent(renderer)
        assert 0.<=b.x0<b.x1<=fig.bbox.x1 and 0.<=b.y0<b.y1<=fig.bbox.y1
    for j in range(3):
        left=fig.texts[6+j*3].get_window_extent(renderer)
        right=fig.texts[7+j*3].get_window_extent(renderer)
        assert left.x1<right.x0
    return fig


def checks():
    data=fixture()
    for k in range(5):
        x=deepcopy(data)
        if k==0:
            x['totals'][label(TAGS[0],76)]['success']+=1
        elif k==1:
            x['stats']['rows']['shift']['pp']+=.1
        elif k==2:
            x['stats']['rows']['slope']['joint'][0]-=.01
        elif k==3:
            x['settings']['selected']='other'
        else:
            x['ages']=x['ages'][1:]
        try:
            table(x)
        except AssertionError:
            continue
        raise AssertionError(k)
    for gap in [None,np.zeros(8,dtype=int),np.arange(8)*27]:
        x=deepcopy(data)
        if gap is not None:
            for a,g in zip(AGES,gap,strict=True):
                x['pairs'][str(a)]['clean']['net']=int(g)
                x['totals'][label(TAGS[1],a)]['success']=x['totals'][label(TAGS[0],a)]['success']+int(g)
            if gap.any():
                x['stats']=calc(gap)
            else:
                x['stats']=dict(seed=SEED,reps=REPS,clusters=SIZES,**family(np.zeros(8),np.zeros((REPS,8))))
        f=layout(x)
        if gap is None and len(sys.argv)>1:
            f.text(.44,.59,'排版样例 / 非结果',alpha=.3,rotation=22,ha='center',size=22)
            f.savefig(sys.argv[1],dpi=84)
        plt.close(f)


if __name__=='__main__':
    checks()
    print('Fixed curves, signs, intervals, invalid inputs and degeneracy layout tested')
