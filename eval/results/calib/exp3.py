import pickle, numpy as np, json, cv2
from common import *
F = pickle.load(open('frames.pkl','rb'))
def cam_chain(sd_tok, k):
    t = sd_tok
    for _ in range(abs(k)):
        t = data.sample_data[t]['next' if k > 0 else 'prev']
        if not t: return None
    return t
def speed(f):
    nxt = data.sample_data[f.lid_sd]['next']
    if not nxt: return 0.0
    g1 = data.ego_pose[data.sample_data[nxt]['ego_pose_token']]; g0 = data.ego_pose[data.sample_data[f.lid_sd]['ego_pose_token']]
    dt = (data.sample_data[nxt]['timestamp'] - f.t_lid) / 1e6
    return float(np.linalg.norm(np.asarray(g1['translation']) - g0['translation']) / dt)
rows = []
for f in F:
    v = speed(f)
    for k in (-2, -1, 0, 1, 2):
        sd = cam_chain(f.cam_sd, k)
        if sd is None: continue
        s = data.sample_data[sd]
        img = cv2.imread(str(DATAROOT / s['filename']), cv2.IMREAD_GRAYSCALE)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        e = np.sqrt(gx*gx+gy*gy); e = np.clip(e / (np.percentile(e, 99) + 1e-6), 0, 1); e = cv2.GaussianBlur(e, (0,0), 1.0)
        g = Frame(); g.pts, g.disc, g.K, g.w, g.h, g.edge = f.pts, f.disc, f.K, f.w, f.h, e
        T_naive = f.cam_from_ego @ f.ego_from_lidar
        T_comp = f.cam_from_ego @ np.linalg.inv(global_from_ego(sd)) @ f.G_lid @ f.ego_from_lidar
        rows.append(dict(k=k, dt_ms=(s['timestamp'] - f.t_lid)/1e3, speed=v, naive=edge_score(g, T_naive), comp=edge_score(g, T_comp),
                         shift_m=float(np.linalg.norm((np.linalg.inv(global_from_ego(sd)) @ f.G_lid)[:3,3]))))
json.dump(rows, open('exp3.json','w'))
import collections
print(f"{'ảnh':>8} {'|dt| ms TB':>10} {'ego dịch (m)':>12} {'edge không bù':>14} {'edge có bù':>11} {'bù hơn (%frame)':>16}  | chỉ frame xe chạy > 5 m/s: không bù / có bù")
for k in (-2, -1, 0, 1, 2):
    R = [r for r in rows if r['k'] == k]; Rf = [r for r in R if r['speed'] > 5]
    print(f"{('keyframe' if k==0 else f'sweep {k:+d}'):>8} {np.mean([abs(r['dt_ms']) for r in R]):10.1f} {np.mean([r['shift_m'] for r in R]):12.2f} {np.mean([r['naive'] for r in R]):14.4f} {np.mean([r['comp'] for r in R]):11.4f} {np.mean([r['comp']>r['naive'] for r in R])*100:16.0f}  | {np.mean([r['naive'] for r in Rf]):.4f} / {np.mean([r['comp'] for r in Rf]):.4f} (n={len(Rf)})")
