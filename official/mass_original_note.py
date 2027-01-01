import sys
from pathlib import Path
from global_mass import main

main(Path(sys.argv[1]),'original')
