import importlib.util, sys, numpy as np
sys.path.insert(0, "/home/guoliang/open_question_solver")
paths=["/home/guoliang/multiplier/generations/10/candidate_g0010_-57.852454_973.2_92.py", "/home/guoliang/multiplier/generations/10/candidate_g0010_0010.py"]
cs=[]
for i,path in enumerate(paths):
    spec=importlib.util.spec_from_file_location("candidate_"+str(i),path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    c=m.build_circuit();c.validate();cs.append(c)
samples=np.load("/home/guoliang/multiplier/stimulus.npy",allow_pickle=False)
for start in range(0,len(samples),4096):
    chunk=samples[start:start+4096].tolist()
    a=cs[0].simulate_many(chunk);b=cs[1].simulate_many(chunk)
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            print("RAW_MISMATCH",start+i,chunk[i],x,y);raise SystemExit(1)
print("RAW_EQUAL_ON_STIMULUS",len(samples))
