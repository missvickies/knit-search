"""Fetch only the sweater photos out of Fashionpedia's 3.3 GB zip, saved as crops."""

import io
import threading
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

URL = "https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip"


class Remote(io.RawIOBase):
    """A read-only file whose bytes are requested from a web server as needed."""

    def __init__(self, url, size=None):
        self.url, self.at, self.session = url, 0, requests.Session()
        if size is None:
            head = self.session.head(url, timeout=60)
            head.raise_for_status()
            size = int(head.headers["content-length"])
        self.size = size

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        end = min(self.size, self.at + len(buffer))
        if self.at >= end:
            return 0
        for attempt in range(3):
            try:
                r = self.session.get(self.url, timeout=60,
                                     headers={"Range": f"bytes={self.at}-{end - 1}"})
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
        if r.status_code != 206:
            raise OSError("The server ignored the byte range")
        buffer[:len(r.content)] = r.content
        self.at += len(r.content)
        return len(r.content)


def crop(image, x, y, w, h, margin=0.1, longest=768):
    """The sweater's box plus a margin, shrunk if large."""
    out = image.crop((int(max(0, x - margin * w)), int(max(0, y - margin * h)),
                      int(min(image.width, x + w + margin * w)),
                      int(min(image.height, y + h + margin * h))))
    out.thumbnail((longest, longest))
    return out


def fetch(table, out, workers=8):
    """Save crops/{id}.jpg for each row of the label table. Skips ones already there."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = defaultdict(list)
    for r in pd.read_csv(table).itertuples():
        if not (out / f"{r.id}.jpg").exists():
            todo[r.image].append(r)
    local = threading.local()

    def one(item):
        name, rows = item
        if not hasattr(local, "zip"):
            local.zip = zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 18))
            local.names = {n.rsplit("/", 1)[-1]: n for n in local.zip.namelist()}
        image = Image.open(io.BytesIO(local.zip.read(local.names[name]))).convert("RGB")
        for r in rows:
            part = out / f"{r.id}.part"
            crop(image, r.x, r.y, r.w, r.h).save(part, "JPEG", quality=92)
            part.rename(out / f"{r.id}.jpg")
        return len(rows)

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(one, todo.items()))
