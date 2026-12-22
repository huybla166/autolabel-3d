import pickle,numpy as np,math,ev,sys,json
sys.dont_write_bytecode=True
gt,meta,_=ev.load_gt(); dev,held=ev.splits(gt); RAD=pickle.load(open('radar.pkl','rb'))
split=sys.argv[1]; toks=[t for t in (dev if split=='dev' else held) if t in RAD]
new=pickle.load(open(f'ens_new_{split}.pkl','rb'))
print(split,len(toks),'keyframe có radar /',len(dev if split=='dev' else held))
VEH={'car','truck','bus','trailer','construction_vehicle','motorcycle','bicycle'}
def yaw_of(q):
    w,x,y,z=q; return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def hits(b,R,pad,moving=False):
    c=np.array(b['translation'][:2]); yaw=yaw_of(b['rotation']); w,l,_=b['size']
    d=R[:,:2]-c; cs,sn=math.cos(yaw),math.sin(yaw)
    u=d[:,0]*cs+d[:,1]*sn; v=-d[:,0]*sn+d[:,1]*cs
    m=(np.abs(u)<=l/2+pad)&(np.abs(v)<=w/2+pad)&(R[:,5]==0)&(R[:,6]==3)
    if moving: m&=np.isin(R[:,4],[0,2,6])
    return R[m]
def fuse_vel(res,pad=1.0,mode='radial',classes=VEH,min_score=0.0):
    out={}
    for t in toks:
        ego=meta[t]['ego']; R=RAD[t]; bs=[]
        for b in res.get(t,[]):
            b=dict(b)
            if b['detection_name'] in classes and b['detection_score']>=min_score:
                H=hits(b,R,pad)
                if len(H):
                    c=np.array(b['translation'][:2]); vb=np.array(b.get('velocity',[0,0])[:2],float)
                    r=c-ego; r/=np.linalg.norm(r)+1e-9
                    vr=np.median(H[:,2]*r[0]+H[:,3]*r[1])   # tốc độ xuyên tâm radar (dấu theo r)
                    if mode=='radial': vn=vb-(vb@r)*r+vr*r
                    elif mode=='blend': vn=vb-(vb@r)*r+0.5*(vr+vb@r)*r
                    elif mode=='full': vn=np.array([np.median(H[:,2]),np.median(H[:,3])])
                    b['velocity']=[float(vn[0]),float(vn[1])]
            bs.append(b)
        out[t]=bs
    return out
base=ev.evaluate(new,gt,meta,toks); print('gốc        ',{k:base[k] for k in('mAP','NDS4','AVE')})
for pad in (0.5,1.0,2.0):
    for mode in ('radial','blend'):
        r=ev.evaluate(fuse_vel(new,pad,mode),gt,meta,toks); print(f'pad {pad} {mode:7s}',{k:r[k] for k in('mAP','NDS4','AVE')})
r=ev.evaluate(fuse_vel(new,1.0,'full'),gt,meta,toks); print('pad 1.0 full   ',{k:r[k] for k in('mAP','NDS4','AVE')})
