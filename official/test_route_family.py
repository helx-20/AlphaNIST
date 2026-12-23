"""The two approved training launchers expose the same immutable policy identity at 59k."""
from pathlib import Path
from unittest.mock import patch

import catalog_suite
import global_suite
import route_holdout
import route_tables as tables


def test_family():
    old='1'*64
    fresh='2'*64
    root=Path('not-used')
    def model(r,k):
        assert r==root
        return root/k,dict(parent=old,sha=fresh,log='l')
    names=(*global_suite.ARMS,*catalog_suite.METHODS)
    assert len(set(names))==8
    with patch.object(tables,'locate',lambda *args: (root/'official',old,'a')), \
            patch.object(tables,'digest',lambda path: old if path.name=='official' else fresh), \
            patch.object(tables,'OFFICIAL',old),patch.object(tables,'source',model):
        for name in names:
            key=name+'59'
            which=global_suite.run if name in global_suite.ARMS else catalog_suite.study
            assert route_holdout.suite_for(key) is which
            a,b,v=tables.policies(root,key)
            assert (a,b)==(root/'official',root/key) and v['old']==old and v['new']==fresh
            assert v['new_log']=='l' and v['key']==key
        assert tables.policies(root,'poolplain55')[2]['new']==fresh
        for name in ('adaptive59','histplain55','flowplain58','histtree59-extra','flatplain','poolplain590'):
            for call in (lambda:route_holdout.suite_for(name),lambda:tables.policies(root,name)):
                try:
                    call()
                except AssertionError:
                    continue
                raise ValueError('unregistered policy selection')


if __name__=='__main__':
    test_family()
    print('Routing families and endpoint guards verified.')
