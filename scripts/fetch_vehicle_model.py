#!/usr/bin/env python3
"""Fetch the tested model explicitly; never overwrite an existing checkpoint."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt'
SHA256='55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    target=parser.parse_args().destination
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=SHA256:
            raise SystemExit('Existing file has a different hash; choose another destination')
        print(f'Already verified: {target}');return
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(URL,timeout=60) as source:
            while block:=source.read(1024*1024):tmp.write(block)
        tmp.seek(0);data=tmp.read()
        if hashlib.sha256(data).hexdigest()!=SHA256:raise SystemExit('Checkpoint checksum mismatch')
        with target.open('xb') as dest:dest.write(data)
    print(f'Verified: {target}')


if __name__=='__main__':main()
