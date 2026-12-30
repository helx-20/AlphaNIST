"""Bit layout shared between the population audit and the isolated training ledger reader."""
import numpy as np

KEYS=('object','robot','bounds','switch','held','fixed','same','warn')


def flags(code):
    assert code.dtype==np.uint8 and code.ndim==1
    obj,robot,bound,mismatch,hold,base,same,warn=[(code&(1<<j))!=0 for j in range(8)]
    reject=obj|robot|bound
    assert not (mismatch&~reject).any()
    hit=hold|base
    return dict(total=code>=0,object=obj,robot=robot,bound=bound,switch=mismatch,any=reject,
                always=reject&~mismatch,passed=~reject,held=hold,fixed=base,over=hit,
                held_pass=hold&~reject,fixed_pass=base&~reject,over_pass=hit&~reject,
                same=same,same_pass=same&~reject,over_same_pass=hit&same&~reject,
                same_warn=same&warn,same_calm=same&~warn,same_calm_pass=same&~warn&~reject,
                warn=warn,warn_pass=warn&~reject,object_hold=obj&hold,warn_any=warn&reject,
                same_warn_pass=warn&same&~reject,over_warn_pass=warn&hit&~reject,
                miss=warn&~same&~hit&~reject)
