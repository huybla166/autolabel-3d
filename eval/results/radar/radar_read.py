import numpy as np,os,pickle,math
from collections import defaultdict
ROOT=os.path.expanduser('~/mnt/Final/v1.0-trainval/')
d=pickle.load(open('radar_sd.pkl','rb'))
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('dyn','i1'),('id','<i2'),('rcs','<f4'),('vx','<f4'),('vy','<f4'),('vxc','<f4'),('vyc','<f4'),('qv','i1'),('amb','i1'),('xr','i1'),('yr','i1'),('inv','i1'),('pdh','i1'),('vxr','i1'),('vyr','i1')])
def qmat(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def read(p):
    b=open(p,'rb').read(); i=b.index(b'DATA binary\n')+len(b'DATA binary\n')
    n=int([l for l in b[:i].decode("ascii","ignore").splitlines() if l.startswith("POINTS")][0].split()[1]); return np.frombuffer(b[i:i+n*DT.itemsize],dtype=DT)
out=defaultdict(list); n=0
miss=0
for a in d['sd']:
    if not os.path.exists(ROOT+a['filename']): miss+=1; continue
    r=read(ROOT+a['filename']); cs=d['cs'][a['calibrated_sensor_token']]; po=d['pose'][a['ego_pose_token']]
    Rc=qmat(cs['rotation']); tc=np.array(cs['translation']); Re=qmat(po['rotation']); te=np.array(po['translation'])
    P=np.stack([r['x'],r['y'],r['z']],1).astype(float); V=np.stack([r['vxc'],r['vyc'],np.zeros(len(r))],1).astype(float)
    Pg=(Re@(Rc@P.T+tc[:,None])+te[:,None]).T; Vg=(Re@Rc@V.T).T
    rows=np.column_stack([Pg[:,0],Pg[:,1],Vg[:,0],Vg[:,1],r['dyn'],r['inv'],r['amb'],r['rcs'],r['qv']])
    out[a['sample_token']].append(rows); n+=len(r)
res={t:np.vstack(v) for t,v in out.items()}
print('thiếu file',miss); print(len(res),'sample',n,'target; TB/keyframe',round(n/len(res)))
inv=np.concatenate([v[:,5] for v in res.values()]); amb=np.concatenate([v[:,6] for v in res.values()]); dyn=np.concatenate([v[:,4] for v in res.values()])
print('invalid_state==0:',np.mean(inv==0).round(3),'ambig==3:',np.mean(amb==3).round(3),'dyn counts',np.bincount(dyn.astype(int)))
pickle.dump(res,open('radar.pkl','wb'))
