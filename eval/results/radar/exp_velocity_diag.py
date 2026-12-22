exec(open('rad1.py').read().split("base=ev.evaluate")[0])
rows=[]
for t in toks:
    ego=meta[t]['ego']; R=RAD[t]; G=[g for g in gt[t] if g['name'] in VEH]
    for b in new.get(t,[]):
        if b['detection_name'] not in VEH or b['detection_score']<0.3 or not G: continue
        c=np.array(b['translation'][:2]); d=[np.hypot(*(g['xy']-c)) for g in G]; j=int(np.argmin(d))
        if d[j]>1.0 or np.isnan(G[j]['vel']).any(): continue
        r=c-ego; r/=np.linalg.norm(r)
        vg=G[j]['vel']@r; vb=np.array(b['velocity'][:2])@r
        for pad in (0.5,1.0):
            for mv in (False,True):
                H=hits(b,R,pad,mv)
                if len(H): rows.append((pad,mv,len(H),vg,vb,np.median(H[:,2]*r[0]+H[:,3]*r[1]),np.hypot(*G[j]['vel'])))
A=np.array(rows,float)
for pad in (0.5,1.0):
    for mv in (0,1):
        m=(A[:,0]==pad)&(A[:,1]==mv); S=A[m]
        if not len(S): continue
        eb=np.abs(S[:,4]-S[:,3]); er=np.abs(S[:,5]-S[:,3]); fast=S[:,6]>1
        print(f'pad {pad} chỉ target động={bool(mv)}: n={len(S)}, lỗi xuyên tâm box TB {eb.mean():.3f} / radar {er.mean():.3f}; vật đang chạy (n={fast.sum()}): box {eb[fast].mean():.3f} / radar {er[fast].mean():.3f}; vật đứng: box {eb[~fast].mean():.3f} / radar {er[~fast].mean():.3f}')
