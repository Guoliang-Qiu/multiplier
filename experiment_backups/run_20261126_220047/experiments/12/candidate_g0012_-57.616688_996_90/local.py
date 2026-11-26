"""Target exact low-column compensation and sparse high-column threshold."""
import time
import search as S

if __name__ == '__main__':
    configs=[
        ([(4,1)],[]), ([(4,0)],[]), ([(4,2)],[]),
        ([(4,0),(4,2)],[]),
        ([(4,0),(4,2)],[(4,'OR',((5,0),(5,1)))]),
        ([(4,1),(4,0)],[(4,'COPY',(4,2))]),
        ([(4,1),(4,2)],[(4,'COPY',(4,0))]),
        ([(4,1)],[(4,'COPY',(5,0))]),
        ([(5,0)],[(5,'COPY',(5,2))]),
        ([(5,1)],[(5,'COPY',(5,3))]),
    ]
    for deletion,compensation in configs:
        if time.monotonic()+65>=S.DEADLINE or len(S.RECORDS)>=80:break
        S.trial(deletion,compensation)
    print('FINISH',len(S.RECORDS),S.DEADLINE-time.monotonic())
