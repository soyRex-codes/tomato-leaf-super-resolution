"""Lossless uint8 RGB memory maps; same crop, color math and RNG as PNG loading."""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from tomato_cv.datasets import SRPatchDataset
from tomato_cv.evaluation import rgb_to_y,resize_plane
from tomato_cv.io import file_sha256


class CachedSRPatchDataset(SRPatchDataset):
    def __init__(self,root,scale,*,patch=32,augment=True):
        super().__init__(root,scale,patch=patch,augment=augment)
        directory=Path(root)/'data/cache/sr_rgb'
        self.directory=directory
        manifest=json.loads((directory/'manifest.json').read_text())
        if manifest['sr_pairs_sha256']!=file_sha256(self.root/'artifacts/manifests/sr_pairs.csv'):raise ValueError('Pixel cache belongs to different paired data')
        self.entries=manifest['files'];self.maps=OrderedDict();self.verified=set()
        for row in self.rows:
            for kind in ['lr','hr']:
                if self.entries[row[f'{kind}_path']]['source_sha256']!=row[f'{kind}_sha256']:raise ValueError('Cached source identity mismatch')

    def _crop(self,relative,box):
        entry=self.entries[relative];path=self.directory/entry['cache_file']
        if relative not in self.verified:
            if file_sha256(path)!=entry['cache_sha256']:raise ValueError('Pixel cache file corrupted')
            self.verified.add(relative)
        if relative not in self.maps:
            array=np.load(path,mmap_mode='r',allow_pickle=False)
            if array.dtype!=np.uint8 or list(array.shape)!=entry['shape']:raise ValueError('Cache format mismatch')
            self.maps[relative]=array
            if len(self.maps)>64:
                _,old=self.maps.popitem(last=False);old._mmap.close()
        self.maps.move_to_end(relative)
        left,top,right,bottom=box
        # Copy the crop before another map could be evicted. No full-image decode occurs.
        rgb=np.asarray(self.maps[relative][top:bottom,left:right],dtype=np.float64)/255.
        return rgb_to_y(rgb)

    def __getitem__(self,index):
        row=self.rows[index];p=self.patch;f=self.scale
        width,height=int(row['lr_width']),int(row['lr_height'])
        if min(width,height)<p:raise ValueError('Patch exceeds image size')
        top=int(torch.randint(height-p+1,(1,)));left=int(torch.randint(width-p+1,(1,)))
        lr=self._crop(row['lr_path'],(left,top,left+p,top+p))
        hr=self._crop(row['hr_path'],(f*left,f*top,f*(left+p),f*(top+p)))
        if self.augment:
            if bool(torch.randint(2,(1,))):lr,hr=np.flip(lr,0),np.flip(hr,0)
            if bool(torch.randint(2,(1,))):lr,hr=np.flip(lr,1),np.flip(hr,1)
            turns=int(torch.randint(4,(1,)));lr,hr=np.rot90(lr,turns),np.rot90(hr,turns)
        skip=resize_plane(lr,hr.shape)
        return {key:torch.from_numpy(np.array(value[None],dtype=np.float32,copy=True)) for key,value in [('lr',lr),('hr',hr),('bicubic',skip)]}


def sr_training_dataset(root,cfg):
    cls=CachedSRPatchDataset if cfg.get('data_backend')=='rgb_memmap' else SRPatchDataset
    return cls(root,cfg['scale'],patch=cfg['patch_size'],augment=True)
