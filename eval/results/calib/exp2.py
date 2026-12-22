import pickle, numpy as np, json, time
from scipy.optimize import minimize
from common import *
F = pickle.load(open('frames.pkl','rb'))
rng = np.random.default_rng(1)
sub = F[::8][:10]
def objective(p, frames, w_box=0.5):
    s = 0.0
    for f in frames:
        T = perturb(f.T_start, p[:3], p[3:])
        s += edge_score(f, T) + w_box * box_score(f, T)
    return -s / len(frames)
def refine(frames, iters=250):
    # thô -> tinh: Nelder-Mead từ 0 với simplex ban đầu 1 độ / 0.1 m
    p0 = np.zeros(6); simplex = [p0] + [p0 + e for e in np.diag([1,1,1,0.1,0.1,0.1])]
    r = minimize(objective, p0, args=(frames,), method='Nelder-Mead', options=dict(initial_simplex=np.array(simplex), maxiter=iters, xatol=1e-3, fatol=1e-6))
    return r.x, -r.fun
out = []
cases = [('null (xuất phát đúng)', 0, 0)] + [(f'lệch {a}° + {t} m', a, t) for a, t in ((0.5, 0.05), (1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5))]
for name, a, t in cases:
    errs = []
    for rep in range(3 if a else 1):
        u = rng.normal(size=3); u /= np.linalg.norm(u); v = rng.normal(size=3); v /= np.linalg.norm(v)
        for f in sub: f.T_start = perturb(f.T_true, u*a, v*t)
        t0 = time.time(); p, sc = refine(sub)
        e_before = error_of(sub[0].T_start, sub[0].T_true); e_after = error_of(perturb(sub[0].T_start, p[:3], p[3:]), sub[0].T_true)
        lab_before = float(np.nanmean([label_score(f, f.T_start) for f in sub])); lab_after = float(np.nanmean([label_score(f, perturb(f.T_start, p[:3], p[3:])) for f in sub]))
        errs.append(dict(before=e_before, after=e_after, lab_before=lab_before, lab_after=lab_after, sec=time.time()-t0, move=error_of(perturb(sub[0].T_start, p[:3], p[3:]), sub[0].T_start)))
        print(f"{name:24s} rep{rep}: lệch trước {e_before[0]:.2f}° {e_before[1]:.2f}m -> sau {e_after[0]:.2f}° {e_after[1]:.2f}m | điểm vật vào box {lab_before:.3f} -> {lab_after:.3f} | dịch chuyển tìm được {errs[-1]['move'][0]:.2f}° {errs[-1]['move'][1]:.2f}m | {errs[-1]['sec']:.0f}s", flush=True)
    out.append(dict(name=name, rot=a, trans=t, runs=errs))
json.dump(out, open('exp2.json','w'))
