import sys, os
from concurrent.futures import ThreadPoolExecutor
from remotezip import RemoteZip
URL='https://zenodo.org/records/13305826/files/videos.zip?download=1'
OUT='/home/claude/elte/ext/rehab24/raw'
cam=sys.argv[1]
names=[n for n in RemoteZip(URL).namelist() if cam in n and n.endswith('.mp4')]
def get(n):
    if os.path.exists(os.path.join(OUT,n)): return
    for t in range(3):
        try:
            RemoteZip(URL).extract(n,OUT); print('ok',n,flush=True); return
        except Exception as e: print('retry',n,e,flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(get,names))
print('DONE',len(names))
