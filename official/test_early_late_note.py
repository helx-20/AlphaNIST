"""Validate reports with synthetic and swapped evidence before training."""
import numpy as np
from unittest.mock import patch
import early_late as m
from early_late_note import result
from test_early_late import expect_error

rng=np.random.default_rng(236)
slots=np.tile(np.arange(8),(5,5,1))
y=rng.integers(0,8,size=(4,5,5,8,5),dtype=np.uint8)
y[:,m.SAME,...,4]=y[:,m.SAME,...,0]
panels=[dict(panels=[[tag+str(a)+'.json','abc'] for tag in ['leadPoint','midwayBoth']],
             models={'MR':'ok','MR1':'ok'}) for a in m.AGES]
for v in (y,y*0):
    d=dict(**m.stats(v,slots),ages=m.AGES,methods=m.CODES,outcomes=m.f.NAMES,
           tasks=m.f.TASKS,labels=m.KEYS,inputs=panels,shared=m.SAME)
    d['mr']=(np.array(d['mr'])*512).tolist()
    for r in d['breakdown'].values():
        for k in r:
            r[k]=(np.asarray(r[k])*512).tolist()
    with patch.object(m.f,'digest',return_value='abc'):
        text=result(d)
        assert text.count('交互项')>=3
        d['breakdown']['five']['success_and_removed'][0][0][0]+=1
        expect_error(result,d)
print('report checks passed')
