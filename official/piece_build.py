"""Create an isolated 200-update native audit. No changes to the four ongoing training arms."""
from pathlib import Path
import sys
from clean_high import sealed,write

ENGINE='0bf5e953847371c10942b2fc154c98170671552b9988d60f8fa9e32cf67fa69e'
READER='c146f4dc979cf5e7f9e051562cb1fe8a85e8545a797383d1a71a58a41f443e5c'
EXTRA='5a9a17810827d1a4759d7da8064774e318418ece4102e67a8a52cc00c7eeb0a6'

SCORING="""    from piece_actor import assess,scores,frequency,scaled_score
    u0=len(getattr(drawer,'ledger',[]))+1
    assess(drawer,w,value,u0)
    st=drawer.st
    mu,std=(z.flatten(0,1) for z in st.distribution_params)
    dist=drawer.alg.actor.distribution
    adv=st.advantages.flatten()
    sigma=scaled_score(adv,st.actions.flatten(0,1),mu,std,dist.std_param,dist.std_range,drawer.alg.entropy_coef)
    table=scores(value,adv,drawer.failed.flatten(),sigma)
    count=frequency(table,'mix32',d,N)
    proof=metrics(q,count,d,table[2].repeat(32))
"""


def build(w):
    b=sealed(w/'clean130gsn','version.sha',ENGINE)
    t=sealed(w/'preflight155gsn','files.sha',READER)
    s=sealed(w/'pieceProbe97b','list.sha',EXTRA)
    for name in ['piece_actor.py','piece_exact.py']:
        assert 'core/'+name not in b
        b['core/'+name]=s[name]
    def swap(d,f,a,c):
        assert d[f].count(a)==1,(f,a)
        d[f]=d[f].replace(a,c)
    a='core/'
    swap(b,a+'search_trial.py','(8,7000)','(8,200)')
    swap(b,a+'clean_ancestor.py',"'gsn'","'gst'")
    swap(b,a+'global_draw.py','from prefix_order import layout,metrics','from global_quota import layout,metrics')
    swap(b,a+'global_draw.py','    count=quota(value,d)\n    proof=metrics(q,count,d)\n',SCORING)
    swap(b,a+'global_quota.py','def metrics(gram,count,d):','def metrics(gram,count,d,score):')
    swap(b,a+'global_quota.py','    price=check_optimal(v,count)','    price=check_optimal(score,count)')
    for f in ['clean_review.py','clean_snapshot.py']:
        swap(t,f,'(8,7000)','(8,200)')
        swap(t,f,"'gsn'","'gst'")
    for items in (b,t):
        for filename,txt in items.items():
            if filename.endswith('.py'):compile(txt,filename,'exec')
    print('PROBE',write(w/'clean130gst',b,'version.sha'),write(w/'preflight155gst',t,'files.sha'))


if __name__=='__main__':
    build(Path(sys.argv[1]))
