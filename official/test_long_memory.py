"""Check attribution, recipe and train/evaluation errors using published summaries."""
from unittest.mock import patch
import long_memory as doc


def test():
    key=doc.RULES[0]
    assert doc.render().count('162,255（99.033%）')>=1
    def reject(target,mutate):
        original=doc.read
        def damaged(root,name):
            d,h=original(root,name)
            if name==target:
                mutate(d)
            return d,h
        with patch.object(doc,'read',side_effect=damaged):
            try:
                doc.section(doc.ROOT,key)
            except AssertionError:
                return
            raise AssertionError('unexpected success: '+target)
    reject(key,lambda x:x['training']['m1'].update(half_life_updates=300))
    reject(key,lambda x:x['training']['m2']['ranks'][1]['history'][2].update(first=3549))
    reject(key,lambda x:x['training']['c2']['total'].update(steps=0))
    reject(key,lambda x:x['evaluations'][2]['models']['m2']['safety'].__setitem__(0,-1))
    reject(key+'Cells',lambda x:x['cells'][7].update(net=[10,20]))
    reject('tagMemory53',lambda x:x[key]['by_type'][2].update(band=[0,0]))
    print('LONG_MEMORY_OK')


if __name__=='__main__':
    test()
