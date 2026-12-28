"""Every model retains all native policy parameters except its action sigma."""
from pathlib import Path
import torch
import wide_scale as w
import wide_scale_panel as p
import wide_scaled_stats as st


def test():
    assert len(w.CELLS)==4 and len(p.CELLS)==10
    actor={w.STD:torch.arange(1,9,dtype=torch.float32), 'weight':torch.tensor([1.,2.,3.])}
    for k,(m,a) in zip([p.START,*p.CELLS],st.order(True),strict=True):
        if k==p.START:
            continue
        name=st.at(a,m)[0]
        assert p.CELLS[k]==name[3:-2] and k.endswith(str(a)),(k,m,a,p.CELLS[k],name)
        if k not in w.CELLS:
            continue
        assert w.label(w.CELLS[k])==name
        assert w.stamp(k)['stage']==w.CELLS[k]
        assert w.endpoint(Path.cwd(),k).name==f'model_{a}000.pt'
        assert w.metadata(k).name=='wideScale97'+w.CELLS[k]+'.json'
        out=w.spec(k,actor,'0'*64)
        y=out['actor_state_dict']
        assert torch.equal(actor[w.STD],torch.arange(1,9,dtype=torch.float32))
        assert torch.equal(y['weight'],actor['weight'])
        assert torch.equal(y[w.STD],actor[w.STD]*.6) and out['diagnostic']['name']==name
    print('11 model labels, source bindings, four sigma changes and destinations verified')


if __name__=='__main__':
    test()
