"""Reject forged seed labels, swapped array fingerprints, and incorrectly repeated ranks."""
import re
from clean_material import MATERIAL, PAIRS, conversion, main
from pathlib import Path
import sys


def validate(program,seed,ranks,rows):
    def fields(log,k):
        return log[k]
    body=program[program.index('    mats=fields('):program.index("    assert fields(log,'CLEAN_BOUNDS')")]
    namespace=dict(fields=fields,R=ranks,log=rows)
    exec('def check():\n'+body+'\ncheck()\n',namespace)


def test(root,bank):
    main(root,bank,True)
    checked=0
    for name in PAIRS:
        prog=conversion(root/('preflight155'+name),name)['clean_review.py'].decode()
        seed=int(re.search(r'GrowplainS(\d+)U',prog).group(1))
        nr=int(re.search(r'^R=(\d+)',prog,flags=re.M).group(1))
        def rows():
            return {'GLOBAL_MATERIAL':[[str(seed+i),str(66+i%2),MATERIAL] for i in range(nr)],
                    'POOL_START':[[str(seed+i),'-',MATERIAL,'draw'] for i in range(nr)]}
        validate(prog,seed,nr,rows())
        for i in range(nr):
            for mode in ('seed','material_seed','material','pool','coupled','duplicate'):
                rec=rows()
                a=rec['GLOBAL_MATERIAL'][i]
                b=rec['POOL_START'][i]
                if mode=='seed':a[0]='0'
                if mode=='material_seed':a[1]=str(67-i%2)
                if mode=='material':a[2]='f'*64
                if mode=='pool':b[2]='f'*64
                if mode=='coupled':a[2]=b[2]='f'*64
                if mode=='duplicate':rec['GLOBAL_MATERIAL'].append(a)
                try:validate(prog,seed,nr,rec)
                except (AssertionError,ValueError):checked+=1
                else:raise AssertionError((name,i,mode))
    print('rejected',checked)
    assert checked==120


if __name__=='__main__':
    test(Path(sys.argv[1]),Path(sys.argv[2]))
