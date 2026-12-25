import numpy as np
from examples import dsm_dataset_plate as dp, dsm_symmetry as sy
mat=dp.pf.Material(); L=dp.wall_limits(mat); st=dp.OUT/'walls40'; S=dict(S1=(100.,60.),S2=(170.,300.),S3=(145.,85.),Z=(82.5,182.5),B=(300.,150.)); from examples import dsm_stage6 as s6
g=lambda j,p:tuple(float(v) for v in s6.g_apply(j,p)); n=0
for a,b in (('S1','S1'),('S2','S2'),('S3','S3'),('Z','Z'),('B','B'),('S1','S3'),('S3','S1')):
    p=dp.wall_path(st,S[a],S[b],L)
    if not p.exists(): continue
    W=dp.wm.WallM.load(p)
    for j in range(1,8):
        q=dp.wall_path(st,g(j,S[a]),g(j,S[b]),L)
        if not q.exists(): continue
        V=dp.wm.WallM.load(q); I=sy.wall_image(W,j); n+=1; e=lambda X:max(np.linalg.norm(X.B[k]-V.B[k])/np.linalg.norm(V.B[k]) for k in V.B); print(a,b,sy.NAMES[j],'whole-matrix difference %.1e'%e(I),'| not transformed %.1e'%e(W))
print(n,'pairs compared')
