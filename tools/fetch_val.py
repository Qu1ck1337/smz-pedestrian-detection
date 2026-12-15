"""Чтение соседних JPEG val блоками из закреплённого ZIP64 с проверкой CRC."""
from __future__ import annotations
import hashlib
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIZE = 5669071832
URL = 'https://huggingface.co/datasets/Xing1210/bdd100k/resolve/c45de4b70434647956b4fea75fbbbadc18218f08/bdd100k_images_100k.zip'
OUT = Path('data/mac_val')
REPORT = Path('reports/technical/2026-12-01_mac_val')

def block(start: int, end: int) -> bytes:
    if not 0 <= start < end <= SIZE or end-start > 24_000_000:
        raise ValueError((start,end))
    for attempt in range(6):
        try:
            bounds=f'{start}-{end-1}'
            req=urllib.request.Request(URL+'?bytes='+bounds,headers={'Range':'bytes='+bounds})
            with urllib.request.urlopen(req,timeout=60) as response:
                if response.status!=206 or response.headers['Content-Range']!=f'bytes {bounds}/{SIZE}':
                    raise ValueError('Некорректный диапазон HTTP')
                data=response.read(end-start+1)
            if len(data)!=end-start: raise OSError('Неполный ответ')
            return data
        except (OSError,ValueError):
            if attempt==5: raise
            time.sleep(2**attempt)
    raise RuntimeError()

class Remote(io.RawIOBase):
    def __init__(self) -> None: self.pos=0
    def tell(self) -> int: return self.pos
    def seek(self, offset: int, whence: int=0) -> int:
        self.pos=(0,self.pos,SIZE)[whence]+offset
        if self.pos<0: raise OSError('Отрицательное смещение')
        return self.pos
    def read(self, size: int=-1) -> bytes:
        end=min(SIZE,self.pos+size if size>=0 else SIZE)
        data=block(self.pos,end) if end>self.pos else b''
        self.pos=end
        return data

def fetch(infos: list[zipfile.ZipInfo]) -> dict[str,str]:
    last=infos[-1]
    start=infos[0].header_offset
    payload=block(start,min(SIZE,last.header_offset+last.compress_size+4096))
    result={}
    for info in infos:
        i=info.header_offset-start
        if payload[i:i+4]!=b'PK\x03\x04': raise ValueError(info.filename)
        n,e=struct.unpack_from('<HH',payload,i+26)
        if payload[i+30:i+30+n].decode()!=info.filename: raise ValueError(info.filename)
        j=i+30+n+e
        data=payload[j:j+info.compress_size]
        if info.compress_type==8: data=zlib.decompress(data,-15)
        if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC: raise ValueError(info.filename)
        name=Path(info.filename).name
        (OUT/name).write_bytes(data)
        result[name]=hashlib.sha256(data).hexdigest()
    return result

def main() -> None:
    with zipfile.ZipFile(Remote()) as archive:
        infos=sorted((z for z in archive.infolist() if z.filename.startswith('100k/val/') and z.filename.endswith('.jpg')),key=lambda z:z.header_offset)
    if len(infos)!=10000 or len({i.filename for i in infos})!=10000: raise ValueError('Состав val')
    groups=[]
    for info in infos:
        if not groups or info.header_offset-groups[-1][0].header_offset>3_000_000: groups.append([])
        groups[-1].append(info)
    images={}
    with ThreadPoolExecutor(8) as pool:
        for index,group in enumerate(pool.map(fetch,groups)):
            images.update(group)
            if index%25==0: print('JPEG',len(images),flush=True)
    (REPORT/'images.json').write_text(json.dumps(dict(source=URL,images=dict(sorted(images.items()))),indent=2))
    print(len(images),flush=True)
if __name__=='__main__': main()
