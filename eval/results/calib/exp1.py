import pickle, numpy as np, json
from common import *
F = pickle.load(open('frames.pkl','rb'))
rng = np.random.default_rng(0)
def agg(fn, Ts):  # trung bình trên frame
    v = [fn(f, T) for f, T in zip(F, Ts)]; v = [x for x in v if x == x]; return float(np.mean(v))
base = {k: agg(fn, [f.T_true for f in F]) for k, fn in (('edge', edge_score), ('box', box_score), ('label', label_score))}
print('baseline', {k: round(v, 4) for k, v in base.items()})
rows = []
for kind, mags in (('rot', [0.1, 0.25, 0.5, 1, 2, 5]), ('trans', [0.02, 0.05, 0.1, 0.2, 0.5])):
    for m in mags:
        res = {k: [] for k in base}
        for rep in range(4):
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            Ts = [perturb(f.T_true, u*m if kind=='rot' else [0,0,0], u*m if kind=='trans' else [0,0,0]) for f in F]
            for k, fn in (('edge', edge_score), ('box', box_score), ('label', label_score)):
                res[k].append(agg(fn, Ts))
        r = dict(kind=kind, mag=m, **{k: float(np.mean(v)) for k, v in res.items()})
        rows.append(r)
        print(f"{kind:5s} {m:5}: điểm vật vào box detector {r['label']:.3f} (gốc {base['label']:.3f}) | điểm kiểm tra: edge {r['edge']:.4f} ({r['edge']/base['edge']*100:.0f}% gốc), box {r['box']:.3f} ({r['box']/base['box']*100:.0f}% gốc)")
# per-frame detectability: với 20 frame, z-score của edge so với phân bố baseline per-frame
eb = np.array([edge_score(f, f.T_true) for f in F]); bb = np.array([box_score(f, f.T_true) for f in F])
print('per-frame baseline edge mean/std', eb.mean().round(4), eb.std().round(4), '| box', bb.mean().round(3), bb.std().round(3))
json.dump(dict(base=base, rows=rows, edge_frames=eb.tolist(), box_frames=bb.tolist()), open('exp1.json','w'))
