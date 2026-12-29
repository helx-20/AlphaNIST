"""Use the original action and stream in Backmild. Validate own pilot as well."""
from restart_initial import REFERENCE,TASKS,main
TAGS=('shorthalf','shortboth')
REFERENCE[80]=('Backmild','268e5fcdce40afd5030a311a16b3e015a102da61478730410087e9d4171a0931')
TASKS.update({tag:80 for tag in TAGS})


if __name__=='__main__':
    main()
