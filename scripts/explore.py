import json, numpy as np, hipopy
FN='flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo'
f=hipopy.hipofile(FN); f.open()
BANKS=['BMT::Clusters','BST::Clusters','CVT::Tracks','CVT::Trajectory']
def schema(bank): return json.loads(f.dictionary.getSchema(bank).getSchemaStringJson())
TYP={'F':hipopy.hipopybind.getFloats,'S':hipopy.hipopybind.getShorts,
     'I':hipopy.hipopybind.getInts,'B':hipopy.hipopybind.getBytes,
     'L':hipopy.hipopybind.getLongs,'D':hipopy.hipopybind.getDoubles}
def get(bank, col):
    b=f.banklist[bank]; f.event.getStructure(b)
    t={e['name']:e['type'] for e in schema(bank)['entries']}[col]
    return np.array(TYP[t](b,col))
nev=len(f); rng=np.random.default_rng(0)
idx=list(rng.choice(nev,3,replace=False))+[0,1,2]
for ie in idx:
    f.goToEvent(int(ie)); print('='*30,'EVENT',ie)
    for b in BANKS:
        f.event.getStructure(f.banklist[b]); n=f.getRows(b)
        print(b,'rows',n)
        if n:
            if 'trkID' in [e['name'] for e in schema(b)['entries']]:
                print('  trkID',get(b,'trkID'))
            if b.endswith('Clusters'):
                for c in ['sector','layer','x1','y1','z1','x2','y2','z2']:
                    print('   ',c,np.round(get(b,c),3))
            else:
                print('  ', [e['name'] for e in schema(b)['entries']])
                print('  ID',get(b,'ID'))
