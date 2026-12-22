import json,sys,os,collections,numpy as np
H=os.environ['HOME']+'/qa/';sys.path.insert(0,H)
from extract_lib import iou
F=json.load(open(H+'lidar2d_dump.json'))
WEAK=['construction_vehicle','trailer','motorcycle','bicycle','pedestrian','barrier','truck','bus','traffic_cone','car']
gt_stat={c:collections.Counter() for c in WEAK}; fp_stat={c:collections.Counter() for c in WEAK}; conf=collections.Counter(); size={c:[] for c in WEAK}
for f in F:
    if f['split']!='test': continue
    gts=[g for g in f['gt']]; dets=sorted([d for d in f['cam'] if d['score']>=0.3],key=lambda d:-d['score'])
    # greedy class-aware matching for TP
    used=set(); status=[]
    for d in dets:
        best,bj=0.5,-1
        for j,g in enumerate(gts):
            if j in used or g['ignore'] or g['label']!=d['label']: continue
            v=iou(d['bbox'],g['bbox'])
            if v>=best: best,bj=v,j
        if bj>=0: used.add(bj); status.append(('tp',bj))
        else: status.append(('fp',None))
    for j,g in enumerate(gts):
        if g['ignore'] or g['label'] not in WEAK: continue
        c=g['label']; size[c].append(g['bbox'][3]-g['bbox'][1])
        if j in used: gt_stat[c]['đúng']+=1; continue
        # why missed?
        same=[(iou(d['bbox'],g['bbox']),d) for d in dets if d['label']==c]; other=[(iou(d['bbox'],g['bbox']),d) for d in dets if d['label']!=c]
        ms=max(same,key=lambda x:x[0],default=(0,None)); mo=max(other,key=lambda x:x[0],default=(0,None))
        if mo[0]>=0.5: gt_stat[c]['nhầm lớp']+=1; conf[(c,mo[1]['label'])]+=1
        elif ms[0]>=0.3: gt_stat[c]['lệch box (IoU 0.3-0.5)']+=1
        elif ms[0]>=0.5: gt_stat[c]['trùng (box khác đã ghép)']+=1
        else:
            # weak detection below threshold?
            low=[d for d in f['cam'] if d['score']<0.3 and iou(d['bbox'],g['bbox'])>=0.5]
            if low: gt_stat[c]['có box nhưng score < 0.3' + (' cùng lớp' if any(d['label']==c for d in low) else ' khác lớp')]+=1
            else: gt_stat[c]['sót hẳn']+=1
    for d,(s,_) in zip(dets,status):
        if s!='fp' or d['label'] not in WEAK: continue
        c=d['label']; m=max(((iou(d['bbox'],g['bbox']),g) for g in gts),key=lambda x:x[0],default=(0,None))
        if m[0]>=0.5 and m[1]['ignore']: fp_stat[c]['trùng vật bị bỏ qua (khuất)']+=1
        elif m[0]>=0.5 and m[1]['label']!=c: fp_stat[c]['sai lớp (vật thật là '+m[1]['label']+')']+=1
        elif m[0]>=0.5: fp_stat[c]['trùng (vật đã có box khác)']+=1
        elif m[0]>=0.1: fp_stat[c]['lệch box']+=1
        else: fp_stat[c]['nền']+=1
for c in WEAK:
    n=sum(gt_stat[c].values()); fpn=sum(fp_stat[c].values())
    print(f"== {c}: {n} vật GT (cao trung vị {np.median(size[c]) if size[c] else 0:.0f} px), {fpn} box sai")
    print('  vật GT:', ', '.join(f"{k} {v} ({v/n:.0%})" for k,v in gt_stat[c].most_common()))
    print('  box sai:', ', '.join(f"{k} {v} ({v/max(fpn,1):.0%})" for k,v in fp_stat[c].most_common(6)))
print('nhầm lớp (GT -> dự đoán):', conf.most_common(12))
