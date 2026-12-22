import json,os,pickle,ev
R=os.path.expanduser('~/mnt/Final/v1.0-trainval/v1.0-trainval/')
gt,meta,_=ev.load_gt(); want=set(gt)
cs={c['token']:c for c in json.load(open(R+'calibrated_sensor.json'))}
sens={s['token']:s['channel'] for s in json.load(open(R+'sensor.json'))}
out=[]; buf=[]
with open(R+'sample_data.json') as f:
    for line in f:
        s=line.strip()
        if s=='{': buf=[s]
        elif s in('},','}'):
            buf.append('}'); a=json.loads(''.join(buf)); buf=[]
            if a['is_key_frame'] and a['sample_token'] in want and 'RADAR' in a['filename']:
                out.append(a)
        elif buf: buf.append(s)
print(len(out))
pickle.dump(dict(sd=out,cs=cs),open('radar_sd.pkl','wb'))
