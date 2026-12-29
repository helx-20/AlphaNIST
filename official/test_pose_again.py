"""Boundary ownership and exhaustive outcomes for repeat measurements."""
import numpy as np
from pose_again import labels,transition


def main():
    outcomes=[]
    expected=[]
    for f in [0,1]:
        for o in range(2-f):
            for s in [0,1]:
                for t in [0,1]:
                    if f or o or s or t:
                        outcomes.append([0,f,o,s,t])
                        expected.append(1 if f else 2 if o else 0 if s else 3)
    np.testing.assert_array_equal(labels(np.array(outcomes,bool)),expected)
    x,y,e,t=np.array([(x,y,e,t) for x in range(4) for y in range(4)
                      for e in (False,True) if not e or x==y for t in (1,2)]).T
    m=transition(x,y,e.astype(bool),t)
    np.testing.assert_array_equal(m['matrix'],2*np.eye(4)+2)
    assert m['first']==m['later']==[1,1,2,1] and m['added']==6
    assert m['original_force']==[2,2,4,2]
    print('OK',len(expected),len(x))


if __name__=='__main__':
    main()
