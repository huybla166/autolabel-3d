"""Bộ chấm nuScenes detection tự viết (numpy), GT lấy từ infos pkl của mmdet3d. Không có AAE, không lọc bike rack."""
import pickle, json, math, os, sys
import numpy as np
from collections import defaultdict
REPO=os.path.expanduser('~/mnt/Final/P-130')
CLS=['car','truck','trailer','bus','construction_vehicle','bicycle','motorcycle','pedestrian','traffic_cone','barrier']
RANGE=dict(car=50,truck=50,bus=50,trailer=50,construction_vehicle=50,pedestrian=40,motorcycle=40,bicycle=40,traffic_cone=30,barrier=30)
DTH=[0.5,1.0,2.0,4.0]
def yaw_of(q):
    w,x,y,z=q; return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def load_gt():
    d=pickle.load(open(os.path.expanduser('~/work/nuscenes_infos_val.pkl'),'rb'))
    gt={}; meta={}; scenes=[]; prev=None
    for x in d['data_list']:
        l2e=np.array(x['lidar_points']['lidar2ego']); e2g=np.array(x['ego2global']); T=e2g@l2e
        log=x['lidar_points']['lidar_path'].split('__')[0]
        if prev is None or log!=prev[0] or abs(x['timestamp']-prev[1])>1.5: scenes.append([])
        scenes[-1].append((x['token'],x['timestamp'])); prev=(log,x['timestamp'])
        ryaw=math.atan2(T[1,0],T[0,0])
        bs=[]
        for i in x['instances']:
            c=i['bbox_label_3d']
            if c<0 or (i['num_lidar_pts']+i['num_radar_pts'])==0: continue
            b=i['bbox_3d']; p=T@np.array([b[0],b[1],b[2],1.0])
            pe=l2e@np.array([b[0],b[1],b[2],1.0])
            name=CLS[c]
            if math.hypot(pe[0],pe[1])>=RANGE[name]: continue
            v=T[:2,:2]@np.array(i['velocity']) if not np.isnan(i['velocity']).any() else np.array([np.nan,np.nan])
            bs.append(dict(name=name,xy=p[:2],z=p[2],size=np.array([b[4],b[3],b[5]]),yaw=b[6]+ryaw,vel=v,npts=int(i['num_lidar_pts'])))
        gt[x['token']]=bs; meta[x['token']]=dict(ego=e2g[:2,3],T=T,x=x)
    return gt,meta,scenes
def load_pred(model):
    p=f'{REPO}/tools3d/work/preds/{model}/pred_instances_3d/results_nusc.json'
    return json.load(open(p))['results']
def filt(results,meta):
    out={}
    for t,bs in results.items():
        e=meta[t]['ego']; o=[]
        for b in sorted(bs,key=lambda b:-b['detection_score'])[:500]:
            if math.hypot(b['translation'][0]-e[0],b['translation'][1]-e[1])<RANGE[b['detection_name']]: o.append(b)
        out[t]=o
    return out
def _iou_scale(a,b):
    m=np.minimum(a,b).prod(); return m/(a.prod()+b.prod()-m)
def evaluate(results,gt,meta,tokens=None,brief=True):
    tokens=[t for t in (tokens or gt.keys())]
    res=filt({t:results.get(t,[]) for t in tokens},meta)
    aps={}; tpm={}
    for c in CLS:
        P=[(b['detection_score'],t,b) for t in tokens for b in res[t] if b['detection_name']==c]
        P.sort(key=lambda x:-x[0])
        G={t:[g for g in gt[t] if g['name']==c] for t in tokens}; npos=sum(len(v) for v in G.values())
        if npos==0: aps[c]=[0.0]*4; tpm[c]=None; continue
        gxy={t:np.array([g['xy'] for g in G[t]]).reshape(-1,2) for t in tokens}
        for di,th in enumerate(DTH):
            taken={t:np.zeros(len(G[t]),bool) for t in tokens}
            tp=np.zeros(len(P)); errs=[]
            for k,(s,t,b) in enumerate(P):
                if len(G[t])==0: continue
                d=np.hypot(gxy[t][:,0]-b['translation'][0],gxy[t][:,1]-b['translation'][1]); d[taken[t]]=np.inf
                j=int(np.argmin(d))
                if d[j]<th:
                    taken[t][j]=True; tp[k]=1
                    if th==2.0:
                        g=G[t][j]; yd=abs((yaw_of(b['rotation'])-g['yaw']+math.pi)%(2*math.pi)-math.pi)
                        if c=='barrier': yd=abs((yaw_of(b['rotation'])-g['yaw']+math.pi/2)%math.pi-math.pi/2)
                        ve=np.hypot(*(np.array(b.get('velocity',[0,0])[:2])-g['vel']))
                        errs.append((d[j],1-_iou_scale(np.array(b['size']),g['size']),yd,ve,s))
            ctp=np.cumsum(tp); cfp=np.cumsum(1-tp); prec=ctp/(ctp+cfp) if len(P) else np.array([]); rec=ctp/npos
            ri=np.linspace(0,1,101)
            pi=np.interp(ri,rec,prec,right=0) if len(P) else np.zeros(101)
            pp=np.clip(pi[11:]-0.1,0,None); aps.setdefault(c,[]).append(float(pp.mean()/0.9))
            if th==2.0:
                if not errs: tpm[c]=[1.0]*4; continue
                E=np.array(errs); n=len(E); rec_tp=np.arange(1,n+1)/npos
                # conf theo recall (như devkit): recall tối đa đạt được
                # recall của các TP: chỉ số trong P
                idx=np.where(tp==1)[0]; rtp=rec[idx]
                maxr=int(round(rtp.max()*100)) if len(rtp) else 0
                out=[]
                for m in range(4):
                    col=E[:,m]; ok=~np.isnan(col)
                    cm=np.nancumsum(col)/np.maximum(np.cumsum(ok),1)
                    vi=np.interp(ri,rtp,cm,right=0)
                    out.append(float(vi[11:maxr+1].mean()) if maxr>=11 else 1.0)
                tpm[c]=out
    mAP=float(np.mean([np.mean(aps[c]) for c in CLS]))
    def mean_err(m,skip): 
        v=[tpm[c][m] for c in CLS if c not in skip and tpm[c] is not None]; return float(np.mean(v))
    ATE=mean_err(0,());ASE=mean_err(1,());AOE=mean_err(2,('traffic_cone',));AVE=mean_err(3,('traffic_cone','barrier'))
    nds4=(4*mAP+sum(1-min(1,e) for e in (ATE,ASE,AOE,AVE)))/8  # NDS không có AAE (trọng số mAP giữ tỉ lệ 1:1 với TP)
    return dict(mAP=round(mAP,4),NDS4=round(nds4,4),ATE=round(ATE,3),ASE=round(ASE,3),AOE=round(AOE,3),AVE=round(AVE,3),ap={c:round(float(np.mean(aps[c])),3) for c in CLS})
def splits(gt):
    ui=json.load(open(f'{REPO}/eval/results/det3d/centerpoint_voxel/ui_preds.json'))['results']
    dev=[t for t in gt if t in ui]; held=[t for t in gt if t not in ui]; return dev,held
if __name__=='__main__':
    gt,meta,scenes=load_gt(); dev,held=splits(gt)
    print(len(scenes),'scenes',len(dev),len(held))
    for m in sys.argv[1:]:
        r=load_pred(m)
        print(m,'dev',evaluate(r,gt,meta,dev)); print(m,'held',evaluate(r,gt,meta,held))
