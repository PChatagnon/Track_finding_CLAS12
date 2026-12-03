import numpy as np, collections
d=np.load('data/cvt_clusters.npz'); det=d['detector']; lay=d['layer']; sec=d['sector']; y=d['label']; off=d['offsets']
dup_dl=dup_dls=0; tr=0; samesec=0; crosssec=0
for ie in range(len(off)-1):
    sl=slice(off[ie],off[ie+1]); dd=det[sl]; ll=lay[sl]; ss=sec[sl]; yy=y[sl]
    for t in np.unique(yy[yy>0]):
        m=yy==t; tr+=1
        pairs=list(zip(dd[m],ll[m],ss[m]))
        if len(pairs)!=len(set((a,b) for a,b,c in pairs)): dup_dl+=1
        if len(pairs)!=len(set(pairs)): dup_dls+=1
        # sectors per det
        for dv in [0,1]:
            s=set(ss[m][dd[m]==dv].tolist())
            if len(s)>1: crosssec+=1
print('tracks',tr,'with duplicate (det,layer):',dup_dl,'with duplicate (det,layer,sector):',dup_dls,'cross-sector within det:',crosssec)
