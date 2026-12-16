import io, json, sys, numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0,'/home/claude/elte/airs-app'); from airs_app import pose
import pandas as pd, glob; t=pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob('yoga107/shard*.parquet'))])
names=json.loads(pq.read_schema('yoga107/shard0.parquet').metadata[b'huggingface'])['info']['features']['label']['names']
t=t.groupby('label').head(10)          # up to 10 images per pose
m=pose._model(); rows=[]
for _,r in t.iterrows():
    im=np.array(Image.open(io.BytesIO(r.image['bytes'])).convert('RGB'))[:,:,::-1]
    res=m(im,verbose=False,imgsz=pose.WIDTH)[0]
    if res.keypoints is None or len(res.boxes)==0: rows.append(dict(pose=names[r.label],person=0,conf=0.0,good=0)); continue
    i=int((res.boxes.xywh[:,2]*res.boxes.xywh[:,3]).cpu().numpy().argmax()); c=res.keypoints.conf[i].cpu().numpy()
    rows.append(dict(pose=names[r.label],person=1,conf=float(c.mean()),good=int((c>0.3).sum()),kconf=c.round(3).tolist()))
json.dump(rows,open('yoga107/results.json','w'))
print(len(rows),'images', len(set(x['pose'] for x in rows)),'poses')
