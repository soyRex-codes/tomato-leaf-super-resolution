"""Exclusive run ownership, durable CSV journals and validation-only selection."""
from __future__ import annotations
import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import tempfile


def json_numbers(value):
    if isinstance(value,float):
        if math.isnan(value):raise ValueError('NaN metric')
        if math.isinf(value):return 'Infinity' if value>0 else '-Infinity'
    if isinstance(value,dict):return {k:json_numbers(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_numbers(v) for v in value]
    return value


def is_better(task:str,candidate:dict,best:dict|None)->bool:
    if best is None:return True
    if task=='classification':
        key=lambda x:(float(x['val_accuracy']),-float(x['val_loss']),-int(x['global_step']))
    elif task=='super_resolution':
        key=lambda x:(float(x['val_psnr_db']),float(x['val_ssim']),-int(x['global_step']))
    else:raise ValueError('Unknown task')
    return key(candidate)>key(best)


class RunLock:
    def __init__(self,path:Path):self.path=path
    def __enter__(self):
        self.stream=(self.path/'.run.lock').open('a')
        try:fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close();raise RuntimeError('Another process owns this run')
        return self
    def __exit__(self,*args):
        fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN);self.stream.close()


class Journal:
    def __init__(self,path:Path,schemas:dict[str,list[str]],counts:dict|None=None):
        self.streams={};self.writers={};self.counts={}
        for name,fields in schemas.items():
            file=path/f'{name}.csv'
            if counts is not None:
                with file.open(newline='') as stream:
                    reader=csv.DictReader(stream)
                    if reader.fieldnames!=fields:raise ValueError('Journal schema differs')
                    rows=list(reader)
                expected=counts[name]
                if len(rows)<expected:raise RuntimeError('Checkpoint refers to missing durable log rows')
                with file.open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows[:expected])
                self.counts[name]=expected
            else:self.counts[name]=0
            stream=file.open('a',newline='');writer=csv.DictWriter(stream,fieldnames=fields)
            if counts is None:writer.writeheader()
            self.streams[name]=stream;self.writers[name]=writer
    def append(self,name:str,row:dict):
        self.writers[name].writerow(row);self.counts[name]+=1
    def sync(self):
        for stream in self.streams.values():stream.flush();os.fsync(stream.fileno())
    def close(self):
        for stream in self.streams.values():stream.close()


def publish_best(run:Path,relative:str|None):
    if relative is None:return
    destination=run/'best.pt'
    with tempfile.NamedTemporaryFile(dir=run,suffix='.part',delete=False) as stream:
        temporary=Path(stream.name)
        with (run/relative).open('rb') as source:shutil.copyfileobj(source,stream)
        stream.flush();os.fsync(stream.fileno())
    try:os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
