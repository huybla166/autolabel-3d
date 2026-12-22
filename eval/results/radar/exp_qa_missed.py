exec(open('rad1.py').read().split("base=ev.evaluate")[0])
import numpy as np
def auc(s,y):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1); y=np.array(y,bool)
    return (r[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
S=[];H=[];Y=[]
missed=0;missed_hit=0;ghost=0;nR=0
for t in toks:
    R=RAD[t]; ego=meta[t]['ego']
    preds=[b for b in new.get(t,[]) if b['detection_name'] in VEH and b['detection_score']>=0.3]
    used=set()
    for b in sorted(preds,key=lambda b:-b['detection_score']):
        c=np.array(b['translation'][:2]); best=None;bd=2.0
        for i,g in enumerate(gt[t]):
            if i in used or g['name']!=b['detection_name']: continue
            d=np.hypot(*(g['xy']-c))
            if d<bd: best,bd=i,d
        if best is not None: used.add(best)
        S.append(b['detection_score']); H.append(len(hits(b,R,1.0,False))>0); Y.append(best is not None)
    # vật GT xe bị sót (không box >=0.3 trong 2 m): có target radar động không?
    for i,g in enumerate(gt[t]):
        if g['name'] not in VEH or i in used: continue
        gb={'translation':[g['xy'][0],g['xy'][1],0],'rotation':[math.cos(g['yaw']/2),0,0,math.sin(g['yaw']/2)],'size':list(g['size'])}
        missed+=1; missed_hit+= len(hits(gb,R,1.0,True))>0
    # target radar động nằm ngoài mọi box GT (ghost / nền)
    M=R[(R[:,5]==0)&(R[:,6]==3)&np.isin(R[:,4],[0,2,6])]; nR+=len(M)
    inside=np.zeros(len(M),bool)
    for g in gt[t]:
        gb={'translation':[g['xy'][0],g['xy'][1],0],'rotation':[math.cos(g['yaw']/2),0,0,math.sin(g['yaw']/2)],'size':list(g['size'])}
        c=np.array(gb['translation'][:2]); yaw=g['yaw']; w,l,_=g['size']; d=M[:,:2]-c; cs,sn=math.cos(yaw),math.sin(yaw)
        u=d[:,0]*cs+d[:,1]*sn; v=-d[:,0]*sn+d[:,1]*cs; inside|=(np.abs(u)<=l/2+1)&(np.abs(v)<=w/2+1)
    ghost+=(~inside).sum()
S=np.array(S);H=np.array(H,float);Y=np.array(Y)
print(f'box xe >=0.3: n={len(S)}, đúng {Y.mean():.3f}; AUC score {auc(S,Y):.3f}; AUC score+0.1*radar {auc(S+0.1*H,Y):.3f}; +0.2 {auc(S+0.2*H,Y):.3f}; chỉ radar {auc(H,Y):.3f}')
print(f'trong box có radar: đúng {Y[H==1].mean():.3f} (n={int(H.sum())}); không: {Y[H==0].mean():.3f} (n={int((1-H).sum())})')
print(f'vật xe GT bị sót: {missed}, trong đó có target radar động: {missed_hit} ({missed_hit/max(missed,1):.2f})')
print(f'target radar động: {nR}, nằm ngoài mọi box GT: {ghost} ({ghost/max(nR,1):.2f})')
