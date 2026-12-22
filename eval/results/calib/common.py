import sys, json, os, glob
from pathlib import Path
import numpy as np, cv2
ROOT = Path(os.environ['HOME']) / 'mnt/Final/P-130'
sys.path.insert(0, str(ROOT))
from src.services.nuscenes_data import NuScenesMini, box_corners
from src.services.geometry import transform_matrix, apply_transform, quaternion_to_matrix
from src.models.qa_config import load_autolabel_config

DATAROOT = ROOT.parent / 'v1.0-mini'
CACHE = ROOT / 'data/cache_eval2d/yoloe-4bd66b049d'
cfg = load_autolabel_config(ROOT / 'configs/autolabel.yaml')
data = NuScenesMini(DATAROOT, 'v1.0-mini')

def ego_from_sensor(sd_tok):
    cs = data.calibrated_sensor[data.sample_data[sd_tok]['calibrated_sensor_token']]
    return transform_matrix(cs['translation'], cs['rotation'])
def global_from_ego(sd_tok):
    ep = data.ego_pose[data.sample_data[sd_tok]['ego_pose_token']]
    return transform_matrix(ep['translation'], ep['rotation'])
def intrinsic_of(sd_tok):
    cs = data.calibrated_sensor[data.sample_data[sd_tok]['calibrated_sensor_token']]
    return np.asarray(cs['camera_intrinsic'], float)

def rotvec_to_mat(r):
    th = np.linalg.norm(r)
    if th < 1e-12: return np.eye(3)
    k = r / th; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K
def perturb(T, rot_deg_vec, trans_vec):
    """Nhiễu loạn ngoại vi: T' = Delta @ T với Delta = (R(rot), t) trong hệ camera."""
    D = np.eye(4); D[:3,:3] = rotvec_to_mat(np.deg2rad(np.asarray(rot_deg_vec,float))); D[:3,3] = trans_vec
    return D @ T
def error_of(T_est, T_true):
    D = T_est @ np.linalg.inv(T_true)
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3,:3])-1)/2, -1, 1)))
    return ang, float(np.linalg.norm(D[:3,3]))

def project(pts, T, K, w, h, min_depth=1.0):
    pc = apply_transform(T, pts); z = pc[:,2]; ok = z > min_depth
    uv = (K @ pc[ok].T).T; uv = uv[:,:2] / uv[:,2:3]
    inside = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    idx = np.where(ok)[0][inside]
    return uv[inside], z[ok][inside], idx

class Frame:
    pass

def load_frames(scenes, camera='CAM_FRONT', min_score=0.3):
    frames = []
    for scene, idx, tok in data.keyframes(scenes):
        kd = data._keyframe_data[tok]; cam_sd, lid_sd = kd[camera], kd['LIDAR_TOP']
        f = Frame(); f.scene, f.idx, f.tok, f.cam_sd, f.lid_sd = scene, idx, tok, cam_sd, lid_sd
        raw = np.fromfile(DATAROOT / data.sample_data[lid_sd]['filename'], dtype=np.float32).reshape(-1,5)
        f.pts = raw[:,:3].astype(np.float64); f.ring = raw[:,4].astype(int)
        f.K = intrinsic_of(cam_sd); sd = data.sample_data[cam_sd]; f.w, f.h = sd['width'], sd['height']
        f.t_cam, f.t_lid = sd['timestamp'], data.sample_data[lid_sd]['timestamp']
        f.cam_from_ego = np.linalg.inv(ego_from_sensor(cam_sd)); f.ego_from_lidar = ego_from_sensor(lid_sd)
        f.G_cam, f.G_lid = global_from_ego(cam_sd), global_from_ego(lid_sd)
        f.T_true = f.cam_from_ego @ np.linalg.inv(f.G_cam) @ f.G_lid @ f.ego_from_lidar  # có bù ego giữa 2 mốc
        f.T_naive = f.cam_from_ego @ f.ego_from_lidar  # không bù
        img = cv2.imread(str(DATAROOT / sd['filename']), cv2.IMREAD_GRAYSCALE)
        f.gray = img
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        e = np.sqrt(gx*gx+gy*gy); e = e / (np.percentile(e, 99) + 1e-6); e = np.clip(e, 0, 1)
        f.edge = cv2.GaussianBlur(e, (0,0), 3)  # làm mượt để hàm mục tiêu trơn
        cf = CACHE / f'{cam_sd}.json'
        f.dets = [d for d in json.load(open(cf))] if cf.exists() else []
        f.dets = [d for d in f.dets if d['score'] >= min_score]
        # object points: điểm nằm trong GT box 3D (hệ lidar)
        lid_from_global = np.linalg.inv(f.G_lid @ f.ego_from_lidar)
        f.objs = []
        for ann in data._annotations_of_sample.get(tok, []):
            lab = cfg.gt_category_map.get(data.category_of_instance[ann['instance_token']])
            if lab is None or ann['num_lidar_pts'] < 5: continue
            c = apply_transform(lid_from_global, box_corners(ann['translation'], ann['size'], ann['rotation']))
            # điểm trong box: biến đổi về hệ box
            R = quaternion_to_matrix(ann['rotation']); ctr = np.asarray(ann['translation'])
            lp = apply_transform(f.G_lid @ f.ego_from_lidar, f.pts)  # global
            loc = (lp - ctr) @ R
            w_, l_, h_ = ann['size']
            m = (np.abs(loc[:,0])<=l_/2)&(np.abs(loc[:,1])<=w_/2)&(np.abs(loc[:,2])<=h_/2)
            if m.sum() >= 5: f.objs.append(dict(label=lab, mask=m, vis=ann['visibility_token']))
        # lidar discontinuity per point (theo ring, thứ tự góc)
        d = np.linalg.norm(f.pts[:,:2], axis=1); disc = np.zeros(len(d))
        az = np.arctan2(f.pts[:,1], f.pts[:,0])
        for r in np.unique(f.ring):
            ii = np.where(f.ring==r)[0]; o = ii[np.argsort(az[ii])]; dd = d[o]
            dif = np.maximum(np.abs(np.r_[dd[1:], dd[0]] - dd), np.abs(dd - np.r_[dd[-1], dd[:-1]]))
            disc[o] = np.clip(dif, 0, 5) / 5
        f.disc = disc
        frames.append(f)
    return frames

def edge_score(f, T):
    uv, z, idx = project(f.pts, T, f.K, f.w, f.h)
    if len(idx) == 0: return 0.0
    e = f.edge[uv[:,1].astype(int), uv[:,0].astype(int)]
    return float((e * f.disc[idx]).sum() / max(f.disc[idx].sum(), 1e-6))

def box_score(f, T):
    """Calib-Anything rút gọn với box thay mask: tỉ lệ điểm trong box detector có độ sâu gần độ sâu vật (phân vị 25 ±1.5 m)."""
    uv, z, idx = project(f.pts, T, f.K, f.w, f.h)
    tot = ok = 0
    for d in f.dets:
        x1,y1,x2,y2 = d['bbox']; cx1, cx2 = x1+0.2*(x2-x1), x2-0.2*(x2-x1); cy1, cy2 = y1+0.15*(y2-y1), y2-0.15*(y2-y1)
        m = (uv[:,0]>=cx1)&(uv[:,0]<=cx2)&(uv[:,1]>=cy1)&(uv[:,1]<=cy2)
        if m.sum() < 5: continue
        zz = z[m]; q = np.percentile(zz, 25); ok += (np.abs(zz-q) <= 1.5).sum(); tot += m.sum()
    return ok / tot if tot else 0.0

def label_score(f, T):
    """Tỉ lệ điểm của vật (theo GT 3D) rơi vào box detector cùng lớp."""
    uv, z, idx = project(f.pts, T, f.K, f.w, f.h)
    pos = -np.ones(len(f.pts), int); pos[idx] = np.arange(len(idx))
    hit = tot = 0
    for o in f.objs:
        pi = pos[o['mask']]; pi = pi[pi>=0]
        if len(pi) == 0: continue
        u = uv[pi]; tot += len(pi); best = 0
        for d in f.dets:
            if d['label'] != o['label']: continue
            x1,y1,x2,y2 = d['bbox']; inb = ((u[:,0]>=x1)&(u[:,0]<=x2)&(u[:,1]>=y1)&(u[:,1]<=y2)).sum()
            best = max(best, inb)
        hit += best
    return hit / tot if tot else float('nan')
