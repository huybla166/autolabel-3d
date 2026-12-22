import json,os,pickle
R=os.path.expanduser('~/mnt/Final/v1.0-trainval/v1.0-trainval/')
d=pickle.load(open('radar_sd.pkl','rb')); want={a['ego_pose_token'] for a in d['sd']}
out={}; buf=[]
with open(R+'ego_pose.json') as f:
    for line in f:
        s=line.strip()
        if s=='{': buf=[s]
        elif s in('},','}'):
            buf.append('}'); a=json.loads(''.join(buf)); buf=[]
            if a['token'] in want: out[a['token']]=a
        elif buf: buf.append(s)
print(len(out),len(want)); d['pose']=out; pickle.dump(d,open('radar_sd.pkl','wb'))
