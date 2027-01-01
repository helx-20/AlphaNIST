"""Build the short same-quota ordering study from immutable training and diagnostic files."""
from pathlib import Path
from clean_high import sealed,write
import sys
ENGINE='0bf5e953847371c10942b2fc154c98170671552b9988d60f8fa9e32cf67fa69e'
READER='c146f4dc979cf5e7f9e051562cb1fe8a85e8545a797383d1a71a58a41f443e5c'
EXTRA='e6f5bb21a49208f4bf83864102de80ebcaaad12fa20a966f513cdfcafbf680c9'


def build(w):
    b=sealed(w/'clean130gsn','version.sha',ENGINE)
    t=sealed(w/'preflight155gsn','files.sha',READER)
    s=sealed(w/'strata97b','list.sha',EXTRA)
    for key in ('strata_actor','strata_twenty','strata_order','strata_dispersion','global_quota'):
        nm=key+'.py'
        if key=='global_quota':
            assert b['core/'+nm].replace('d in (4,8)','d in (4,8,16)')==s[nm]
        else:
            assert 'core/'+nm not in b
        b['core/'+nm]=s[nm]
    def swap(d,f,a,c):
        assert d[f].count(a)==1,(f,a)
        d[f]=d[f].replace(a,c)
    a='core/'
    swap(b,a+'pool_schedule.py','(8,36,200,500','(8,36,40,200,500')
    swap(b,a+'search_trial.py','(8,7000)','(8,40)')
    swap(b,a+'clean_ancestor.py',"'gsn'","'gsj'")
    swap(b,a+'global_draw.py','from prefix_order import layout,metrics','from global_quota import layout,metrics')
    swap(b,a+'global_draw.py','    pick=layout(count,order,shift,d)',"""    from strata_order import signals,sorted_order
    from strata_actor import assess
    beta=drawer.alg.entropy_coef
    sigma,mu=signals(drawer.st,drawer.alg.actor.distribution,beta)
    new=sorted_order(count,order,sigma,mu)
    u0=len(getattr(drawer,'ledger',[]))+1
    assess(drawer,w,value,order,u0,count,new)
    pick=layout(count,new,shift,d)""")
    for f in ['clean_review.py','clean_snapshot.py']:
        swap(t,f,'(8,7000)','(8,40)')
        swap(t,f,"'gsn'","'gsj'")
    swap(t,'clean_review.py',"['2', '3']","['4', '5']")
    for items in (b,t):
        for filename,txt in items.items():
            if filename.endswith('.py'):compile(txt,filename,'exec')
    print('STRATA_BUILD',write(w/'clean130gsj',b,'version.sha'),write(w/'preflight155gsjv',t,'files.sha'))


if __name__=='__main__':build(Path(sys.argv[1]))
