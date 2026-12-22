import pickle, numpy as np, json
from common import *
F = pickle.load(open('frames.pkl','rb'))
# a) lệch pixel do không bù chuyển động ego giữa mốc camera và mốc LiDAR (keyframe)
sh = []
for f in F:
    for o in f.objs:
        p = f.pts[o['mask']]
        a, za, ia = project(p, f.T_true, f.K, f.w, f.h); b, zb, ib = project(p, f.T_naive, f.K, f.w, f.h)
        common = np.intersect1d(ia, ib)
        if len(common) < 5: continue
        pa = {i: k for k, i in enumerate(ia)}; pb = {i: k for k, i in enumerate(ib)}
        d = np.linalg.norm(a[[pa[i] for i in common]] - b[[pb[i] for i in common]], axis=1)
        sh.append((float(np.median(d)), float(np.median(za[[pa[i] for i in common]]))))
sh = np.array(sh)
print(f"a) keyframe, không bù ego (|dt| TB 35 ms): lệch pixel trung vị của điểm vật {np.median(sh[:,0]):.1f} px, phân vị 90 {np.percentile(sh[:,0],90):.1f} px; vật < 15 m: {np.median(sh[sh[:,1]<15,0]):.1f} px")
lab_true = np.nanmean([label_score(f, f.T_true) for f in F]); lab_naive = np.nanmean([label_score(f, f.T_naive) for f in F])
print(f"   điểm vật vào box detector: có bù {lab_true:.3f}, không bù {lab_naive:.3f}")
# b) deskew: thời gian từng điểm theo góc phương vị; pose ego nội suy giữa sweep LiDAR trước và keyframe
rows = []
for f in F:
    prev = data.sample_data[f.lid_sd]['prev']
    if not prev: continue
    G0 = global_from_ego(prev); t0 = data.sample_data[prev]['timestamp']; G1 = f.G_lid; t1 = f.t_lid
    az = np.arctan2(f.pts[:,1], f.pts[:,0])
    # giả thiết: timestamp = cuối vòng quét, quét ngược chiều kim đồng hồ; thử cả hai chiều
    out = {}
    for sign in (1, -1):
        frac = ((sign*az) % (2*np.pi)) / (2*np.pi)  # 0 = đầu vòng, 1 = cuối
        tp = t0 + (t1 - t0) * frac  # thô: chia theo khoảng 50 ms trước mốc
        # pose nội suy tuyến tính (tịnh tiến) + giữ nguyên quay của keyframe (quay thay đổi nhỏ trong 50 ms)
        w = ((tp - t0) / (t1 - t0))[:, None]
        trans = (1-w) * G0[:3,3] + w * G1[:3,3]
        # điểm -> ego (keyframe) -> global theo pose tại thời điểm điểm -> về hệ lidar keyframe
        pe = apply_transform(f.ego_from_lidar, f.pts)
        pg = (G1[:3,:3] @ pe.T).T + trans
        pl = apply_transform(np.linalg.inv(f.G_lid @ f.ego_from_lidar), pg)
        g = Frame(); g.__dict__.update(f.__dict__); g.pts = pl
        out[sign] = (edge_score(g, f.T_true), label_score(g, f.T_true))
    v = np.linalg.norm(G1[:3,3] - G0[:3,3]) / ((t1 - t0)/1e6)
    rows.append(dict(speed=float(v), base_edge=edge_score(f, f.T_true), base_lab=label_score(f, f.T_true), ccw=out[1], cw=out[-1]))
R = [r for r in rows if r['speed'] > 5]
for name, S in (('mọi frame', rows), ('xe chạy > 5 m/s', R)):
    print(f"b) deskew, {name} (n={len(S)}): edge gốc {np.mean([r['base_edge'] for r in S]):.4f} | deskew chiều A {np.mean([r['ccw'][0] for r in S]):.4f} | chiều B {np.mean([r['cw'][0] for r in S]):.4f}"
          f" ; điểm vật vào box: gốc {np.nanmean([r['base_lab'] for r in S]):.3f} | A {np.nanmean([r['ccw'][1] for r in S]):.3f} | B {np.nanmean([r['cw'][1] for r in S]):.3f}")
json.dump(dict(shift=sh.tolist(), deskew=rows), open('exp4.json','w'))
