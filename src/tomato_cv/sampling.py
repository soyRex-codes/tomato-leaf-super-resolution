"""Explicit single-worker sampler state for reproducible mid-epoch recovery."""
from __future__ import annotations
import math
import torch
from torch.utils.data import DataLoader, Sampler


class ResumableBatchSampler(Sampler[list[int]]):
    def __init__(self, size: int, batch_size: int, *, seed: int=42, shuffle: bool=True, drop_last: bool=False):
        if size < 1 or batch_size < 1:
            raise ValueError('Dataset and batch size must be positive')
        self.size,self.batch_size,self.seed,self.shuffle,self.drop_last=size,batch_size,seed,shuffle,drop_last
        self.start_epoch(0)

    def _order(self, epoch):
        if not self.shuffle:return list(range(self.size))
        return torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+epoch)).tolist()

    def start_epoch(self, epoch: int):
        if not isinstance(epoch,int) or epoch<0:raise ValueError('Invalid epoch')
        self.epoch=epoch;self.cursor=0;self.order=self._order(epoch)

    def __iter__(self):
        while self.cursor<self.size:
            end=min(self.cursor+self.batch_size,self.size)
            if self.drop_last and end-self.cursor<self.batch_size:
                self.cursor=self.size;return
            batch=self.order[self.cursor:end]
            self.cursor=end
            yield batch

    def __len__(self):
        remaining=self.size-self.cursor
        return remaining//self.batch_size if self.drop_last else math.ceil(remaining/self.batch_size)

    def state_dict(self):
        return {'size':self.size,'batch_size':self.batch_size,'seed':self.seed,'shuffle':self.shuffle,
            'drop_last':self.drop_last,'epoch':self.epoch,'cursor':self.cursor,'order':list(self.order)}

    def load_state_dict(self,state):
        for key in ['size','batch_size','seed','shuffle','drop_last']:
            if state[key]!=getattr(self,key):raise ValueError(f'Sampler contract mismatch in {key}')
        epoch,cursor=state['epoch'],state['cursor']
        if not isinstance(epoch,int) or epoch<0 or not isinstance(cursor,int) or not 0<=cursor<=self.size:
            raise ValueError('Invalid sampler position')
        if cursor!=self.size and cursor%self.batch_size:
            raise ValueError('Sampler cursor must lie on a consumed batch boundary')
        if state['order']!=self._order(epoch):raise ValueError('Sampler order differs from the declared seed/epoch')
        self.epoch,self.cursor,self.order=epoch,cursor,list(state['order'])


def resumable_loader(dataset,sampler:ResumableBatchSampler,*,num_workers:int=0):
    if num_workers!=0:
        raise ValueError('Exact mid-epoch replay is currently verified only without worker prefetch')
    if len(dataset)!=sampler.size:raise ValueError('Dataset size does not match sampler')
    # DataLoader's iterator base seed must not consume the RNG used for augmentation/dropout.
    return DataLoader(dataset,batch_sampler=sampler,num_workers=0,generator=torch.Generator().manual_seed(0))
