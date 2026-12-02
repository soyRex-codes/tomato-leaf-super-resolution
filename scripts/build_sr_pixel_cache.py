"""Build an immutable, lossless training-image cache from audited source PNGs."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tomato_cv.io import save_json,file_sha256

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    directory=ROOT/'data/cache/sr_rgb';directory.mkdir(parents=True,exist_ok=True)
    with (ROOT/'artifacts/manifests/sr_pairs.csv').open() as stream:rows=[r for r in csv.DictReader(stream) if r['dataset']=='DIV2K' and r['split']=='train']
    sources={r[f'{kind}_path']:r[f'{kind}_sha256'] for r in rows for kind in ['lr','hr']}
    def build(item):
        relative,digest=item;source=ROOT/relative
        if file_sha256(source)!=digest:raise ValueError('Source PNG changed since the audit')
        name=hashlib.sha256(relative.encode()).hexdigest()+'.npy';path=directory/name
        with Image.open(source) as image:array=np.asarray(image.convert('RGB'))
        temporary=path.with_suffix('.part')
        with temporary.open('wb') as stream:
            np.save(stream,array,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
        cached=np.load(path,mmap_mode='r',allow_pickle=False)
        if not np.array_equal(cached,array):raise ValueError('Cache pixel comparison failed')
        cached._mmap.close()
        return relative,{'cache_file':name,'source_sha256':digest,'cache_sha256':file_sha256(path),'shape':list(array.shape)}
    files={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,(relative,entry) in enumerate(pool.map(build,sorted(sources.items())),1):
            files[relative]=entry
            if n%100==0:print(n,'/',len(sources),'cached',flush=True)
    save_json(directory/'manifest.json',{'schema_version':1,'format':'lossless uint8 RGB NPY memory maps',
        'sr_pairs_sha256':file_sha256(ROOT/'artifacts/manifests/sr_pairs.csv'),'files':files})
    print('Completed',len(files),'lossless image maps',flush=True)
