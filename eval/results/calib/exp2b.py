import pickle, numpy as np, json, time, cv2
from scipy.optimize import minimize
from common import *
F = pickle.load(open('frames.pkl','rb'))
rng = np.random.default_rng(1)
sub = F[::3][:27]
# bản đồ cạnh hai mức: mượt (sigma 3) để bắt lệch lớn, sắc (sigma 1) để tinh
for f in sub:
    gx = cv2.Sobel(f.gray, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(f.gray, cv2.CV_32F, 0, 1, ksize=3)
    e = np.sqrt(gx*gx+gy*gy); e = np.clip(e / (np.percentile(e, 99) + 1e-6), 0, 1)
    f.edge_fine = cv2.GaussianBlur(e, (0,0), 1.0); f.edge_coarse = f.edge
def obj(p, frames, which, rot_only):
    s = 0.0
    for f in frames:
        f.edge = which
        if hasattr(f, 'edge_fine'): f.edge = f.edge_fine if which == 'fine' else f.edge_coarse
        T = perturb(f.T_start, p[:3], [0,0,0] if rot_only else p[3:])
        s += edge_score(f, T)
    return -s / len(frames)
def refine(frames, rot_only=True):
    n = 3 if rot_only else 6
    p = np.zeros(n)
    for which, step in (('coarse', 1.0), ('fine', 0.3)):
        simplex = [p] + [p + e for e in np.diag([step]*3 + ([step*0.1]*3 if n == 6 else []))]
        r = minimize(obj, p, args=(frames, which, rot_only), method='Nelder-Mead', options=dict(initial_simplex=np.array(simplex), maxiter=200, xatol=1e-3, fatol=1e-7))
        p = r.x
    return p
for rot_only in (True, False):
    print('--- chỉ xoay' if rot_only else '--- xoay + tịnh tiến', f'({len(sub)} frame, edge 2 mức)')
    for name, a, t in [('null', 0, 0), ('0.5°', 0.5, 0.05), ('1°', 1, 0.1), ('2°', 2, 0.2), ('3°', 3, 0.3), ('5°', 5, 0.5)]:
        for rep in range(1 if a == 0 else 3):
            u = rng.normal(size=3); u /= np.linalg.norm(u); v = rng.normal(size=3); v /= np.linalg.norm(v)
            for f in sub: f.T_start = perturb(f.T_true, u*a, v*t)
            t0 = time.time(); p = refine(sub, rot_only)
            Tfix = lambda f: perturb(f.T_start, p[:3], [0,0,0] if rot_only else p[3:])
            eb = error_of(sub[0].T_start, sub[0].T_true); ea = error_of(Tfix(sub[0]), sub[0].T_true)
            lb = float(np.nanmean([label_score(f, f.T_start) for f in sub])); la = float(np.nanmean([label_score(f, Tfix(f)) for f in sub]))
            print(f"{name:5s} rep{rep}: {eb[0]:.2f}° {eb[1]:.2f}m -> {ea[0]:.2f}° {ea[1]:.2f}m | điểm vật vào box {lb:.3f} -> {la:.3f} | {time.time()-t0:.0f}s", flush=True)
