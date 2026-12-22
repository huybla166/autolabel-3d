exec(open('rad1.py').read().split("base=ev.evaluate")[0])
import numpy as np
def tp_of(b,t,th=2.0):
    c=np.array(b['translation'][:2])
    return any(g['name']==b['detection_name'] and np.hypot(*(g['xy']-c))<th for g in gt[t])
# 1) radar có phân biệt box đúng/sai không? (box 0.05..0.3 và box >=0.3)
for lo,hi in ((0.05,0.3),(0.3,1.01)):
    n=np.zeros((2,2))
    for t in toks:
        R=RAD[t]
        for b in new.get(t,[]):
            s=b['detection_score']
            if b['detection_name'] not in VEH or not (lo<=s<hi): continue
            h=len(hits(b,R,1.0,True))>0; n[int(h),int(tp_of(b,t))]+=1
    print(f'điểm [{lo},{hi}): có radar động: {int(n[1].sum())} box, đúng {n[1,1]/max(n[1].sum(),1):.2f}; không: {int(n[0].sum())} box, đúng {n[0,1]/max(n[0].sum(),1):.2f}')
# 2) cứu box: nâng điểm box 0.05..0.3 có radar động
def rescue(res,boost):
    out={}
    for t in toks:
        R=RAD[t]; bs=[]
        for b in res.get(t,[]):
            b=dict(b)
            if b['detection_name'] in VEH and 0.05<=b['detection_score']<0.3 and len(hits(b,R,1.0,True)):
                b['detection_score']=min(1.0,b['detection_score']+boost)
            bs.append(b)
        out[t]=bs
    return out
def pr(res,th=0.3):
    tp=fp=n=0
    for t in toks:
        n+=len(gt[t]); used=set()
        for b in sorted(res[t],key=lambda b:-b['detection_score']):
            if b['detection_score']<th: continue
            c=np.array(b['translation'][:2]); best=None;bd=2.0
            for i,g in enumerate(gt[t]):
                if i in used or g['name']!=b['detection_name']: continue
                d=np.hypot(*(g['xy']-c))
                if d<bd: best,bd=i,d
            if best is None: fp+=1
            else: used.add(best); tp+=1
    return dict(P=round(tp/max(tp+fp,1),3),R=round(tp/n,3),sot=n-tp,thua=fp)
base=ev.evaluate(new,gt,meta,toks); print('gốc  ',base['mAP'],pr(new))
for bo in (0.1,0.2,0.3):
    r=rescue(new,bo); e=ev.evaluate(r,gt,meta,toks); print(f'+{bo} ',e['mAP'],pr(r))
