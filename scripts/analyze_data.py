import numpy as np
d=np.load('data/cvt_clusters.npz')
X=d['features']; sec=d['sector']; lay=d['layer']; det=d['detector']; y=d['label']; off=d['offsets']; ntr=d['n_tracks']
E=len(off)-1
print('nodes',len(X),'events',E,'tracks',ntr.sum(),'mean tracks/ev',ntr.mean())
print('labels: noise',(y<0).mean(),'used',(y>0).mean())
# per detector
for dv,name in [(0,'BST'),(1,'BMT')]:
    m=det==dv
    print(name,'n',m.sum(),'layers',np.bincount(lay[m],minlength=8)[:8],'sectors',sec[m].min(),sec[m].max(),'used frac',(y[m]>0).mean())
    for c in range(6):
        v=X[m,c]; print('   ',['x1','y1','z1','x2','y2','z2'][c],'min %.2f max %.2f mean %.2f'%(v.min(),v.max(),v.mean()))
# midpoint
mid=(X[:,:3]+X[:,3:])/2
print('mid ranges x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f'%(mid[:,0].min(),mid[:,0].max(),mid[:,1].min(),mid[:,1].max(),mid[:,2].min(),mid[:,2].max()))
r=np.hypot(mid[:,0],mid[:,1]); print('r range',r.min(),r.max(),'percentiles',np.percentile(r,[1,50,99]))
# track composition per event
comp=[]
for ie in range(E):
    lo,hi=off[ie],off[ie+1]
    yy=y[lo:hi]; dd=det[lo:hi]
    for t in np.unique(yy[yy>0]):
        comp.append((t,(yy==t).sum(),((yy==t)&(dd==0)).sum(),((yy==t)&(dd==1)).sum()))
comp=np.array(comp)
print('track comp: nmean %.2f nmin %d nmax %d'%(comp[:,1].mean(),comp[:,1].min(),comp[:,1].max()))
print('  bst-only',((comp[:,2]>0)&(comp[:,3]==0)).mean(),'bmt-only',((comp[:,3]>0)&(comp[:,2]==0)).mean())
print('  bst n mean %.2f, bmt n mean %.2f'%(comp[:,2].mean(),comp[:,3].mean()))
# same-track nearest neighbor distances vs random
def ev(i): return slice(off[i],off[i+1])
import itertools
dn=[]; df=[]; dcross=[]
rng=np.random.default_rng(0)
for ie in rng.choice(E,300,replace=False):
    sl=ev(ie); p=mid[sl]; yy=y[sl]; dd=det[sl]
    n=len(p)
    if n<2: continue
    D=np.linalg.norm(p[:,None]-p[None],axis=-1)
    same=(yy[:,None]==yy[None])&(yy[:,None]>0)
    np.fill_diagonal(same,False)
    cross=same&(dd[:,None]!=dd[None])
    # nearest same-track distance per node
    for i in range(n):
        if yy[i]<=0: continue
        j=np.where(same[i])[0]
        if len(j): dn.append(D[i,j].min())
        j2=np.where((yy>0)&(yy!=yy[i]))[0]
        if len(j2): df.append(D[i,j2].min())
    if cross.any(): dcross.extend(D[cross].tolist())
dn=np.array(dn); df=np.array(df); dcross=np.array(dcross)
print('nearest same-track dist: mean %.2f p50 %.2f p90 %.2f p99 %.2f'%(dn.mean(),*np.percentile(dn,[50,90,99])))
print('nearest other-track dist: mean %.2f p50 %.2f p10 %.2f'%(df.mean(),*np.percentile(df,[50,10])))
print('same-track cross-det dist: mean %.2f p50 %.2f p90 %.2f'%(dcross.mean(),*np.percentile(dcross,[50,90])))
# kNN purity
for k in [4,8,12,16,24]:
    pos=neg=0
    for ie in rng.choice(E,500,replace=False):
        sl=ev(ie); p=mid[sl]; yy=y[sl]; n=len(p)
        if n<=k: continue
        D=np.linalg.norm(p[:,None]-p[None],axis=-1); np.fill_diagonal(D,1e9)
        nn=np.argsort(D,axis=1)[:,:k]
        same=(yy[:,None]==yy[nn])&(yy[:,None]>0)
        pos+=same.sum(); neg+=(~same).sum()
    print('k=%d knn edge purity %.3f positive frac %.3f'%(k,pos/(pos+neg),pos/(pos+neg)))
