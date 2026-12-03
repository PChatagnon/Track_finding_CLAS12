import json, numpy as np, hipopy, collections
FN='flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo'
f=hipopy.hipofile(FN); f.open()
TYP={'F':hipopy.hipopybind.getFloats,'S':hipopy.hipopybind.getShorts,'I':hipopy.hipopybind.getInts,'B':hipopy.hipopybind.getBytes,'L':hipopy.hipopybind.getLongs,'D':hipopy.hipopybind.getDoubles}
def sch(b): return {e['name']:e['type'] for e in json.loads(f.dictionary.getSchema(b).getSchemaStringJson())['entries']}
def get(b,c):
    bank=f.banklist[b]; f.event.getStructure(bank)
    return np.array(TYP[sch(b)[c]](bank,c))
S={b:sch(b) for b in ['BMT::Clusters','BST::Clusters','CVT::Tracks']}
stats=[]; tracklens=[]
for ie in range(len(f)):
    f.goToEvent(ie)
    for b in ['BMT::Clusters','BST::Clusters','CVT::Tracks']: f.event.getStructure(f.banklist[b])
    nb,nbst,nt=f.getRows('BMT::Clusters'),f.getRows('BST::Clusters'),f.getRows('CVT::Tracks')
    bmt=get('BMT::Clusters','trkID') if nb else np.array([],int)
    bst=get('BST::Clusters','trkID') if nbst else np.array([],int)
    tid=get('CVT::Tracks','ID') if nt else np.array([],int)
    ids=set(bmt[bmt>=0].tolist())|set(bst[bst>=0].tolist())
    stats.append((nb,nbst,nt,len(ids),len(set(tid.tolist())),int((bmt>=0).sum()),int((bst>=0).sum()),int(bmt.max()) if nb else -1,int(bst.max()) if nbst else -1))
    for t in ids:
        tracklens.append(((bmt==t).sum(),(bst==t).sum()))
stats=np.array(stats)
print('events',len(stats))
print('columns nbmt nbst ntracks ids_unique tid_unique used_bmt used_bst maxbmt maxbst')
for i,c in enumerate(['nBMT','nBST','nTrk','ids','tidUniq','usedBMT','usedBST','maxBMTid','maxBSTid']):
    a=stats[:,i]; print(f'{c:10s} mean={a.mean():8.2f} min={a.min():4d} max={a.max():4d} p50={np.percentile(a,50):6.1f} p95={np.percentile(a,95):6.1f}')
print('trkID vs CVT ID mismatch events:', int((stats[:,3]!=stats[:,4]).sum()))
print('cluster fraction used BMT', stats[:,5].sum()/max(1,stats[:,0].sum()), 'BST', stats[:,6].sum()/max(1,stats[:,1].sum()))
tl=np.array(tracklens); print('track nBMT mean %.2f min %d max %d; nBST mean %.2f min %d max %d'%(tl[:,0].mean(),tl[:,0].min(),tl[:,0].max(),tl[:,1].mean(),tl[:,1].min(),tl[:,1].max()))
print('tracks with BMT clusters', (tl[:,0]>0).mean(), 'with BST', (tl[:,1]>0).mean())
print('event total clusters mean', (stats[:,0]+stats[:,1]).mean(), 'max', (stats[:,0]+stats[:,1]).max())
