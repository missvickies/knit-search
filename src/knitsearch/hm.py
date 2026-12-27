"""Sweater labels and photos from Kaggle's H&M dataset (check its rules before any use).

Labels come from the product descriptions. A detail the text leaves out stays blank,
because H&M often doesn't mention it: blank means unknown, not absent.
"""

import io
import re
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from .photos import Remote

CONTEST = "h-and-m-personalized-fashion-recommendations"
WORDS = {
    "neckline": {"crew": r"round[ -]neck|crew[ -]?neck", "v-neck": r"\bv-neck",
                 "high-neck": r"polo[ -]neck|turtle ?neck|roll[ -]neck|mock|funnel|"
                              r"stand-up collar",
                 "boat": r"boat[ -]neck", "scoop": r"scoop"},
    "sleeve": {"raglan": r"raglan", "drop-shoulder": r"drop(ped)?[ -]shoulder",
               "dolman": r"dolman|batwing"},
    "sleeve_length": {"long": r"\blong\b[^.]{0,40}sleeve", "short": r"\bshort\b[^.]{0,20}sleeve",
                      "three-quarter": r"(3/4|three-quarter)[^.]{0,20}sleeve"},
    "stitch": {"cable": r"cable", "rib": r"rib[ -]knit|ribbed knit",
               "brushed": r"brushed|fluffy|fuzzy|hairy",
               "waffle": r"waffle", "pointelle": r"pointelle|hole-knit|lace"},
}
TEXTURED = r"textur|pattern|moss|purl|garter|structure|jacquard|chunky|knit in a|openwork"
PATTERNS = {"Solid": "plain", "Melange": "plain", "Stripe": "stripe", "Argyle": "colorwork"}


def read_text(text):
    """{group: label} for one description; "" where it names none or several."""
    text = text.lower()
    out = {}
    for group, labels in WORDS.items():
        hits = [label for label, words in labels.items() if re.search(words, text)]
        out[group] = hits[0] if len(hits) == 1 else ""
        if group == "stitch" and not hits and re.search(r"fine[ -]knit", text) \
                and not re.search(TEXTURED, text):
            out[group] = "jersey"
    return out


def label(articles, extra=2):
    """One adult knitwear article per product, plus extra colours of rare styles."""
    a = articles
    a = a[a["product_type_name"].isin(["Sweater", "Cardigan"])
          & (a["garment_group_name"] == "Knitwear")
          & (a["index_group_name"] != "Baby/Children") & a["detail_desc"].notna()]
    out = pd.DataFrame([read_text(t) for t in a["detail_desc"]], index=a.index)
    out.insert(0, "id", a["article_id"])
    out.insert(1, "product", a["product_code"])
    out["type"] = a["product_type_name"].str.lower()
    out["pattern"] = a["graphical_appearance_name"].map(PATTERNS).fillna("")
    rare = out["sleeve"].isin(["raglan", "dolman"]) | (out["stitch"] == "cable")
    nth = out.groupby("product").cumcount()
    return out[(nth == 0) | (rare & (nth <= extra))].reset_index(drop=True)


def trim(image, longest=768):
    """Cut away the plain studio background, or keep it all if that isn't clear."""
    small = image.convert("RGB")
    small.thumbnail((300, 300))
    x = np.asarray(small.filter(ImageFilter.GaussianBlur(1)), dtype=float)
    edge = np.concatenate([x[:8, :8].reshape(-1, 3), x[:8, -8:].reshape(-1, 3)])
    mask = np.abs(x - np.median(edge, axis=0)).max(axis=2) > 14
    rows, cols = [np.flatnonzero(mask.mean(axis=i) > 0.04) for i in (1, 0)]
    if len(rows) and len(cols):
        k = image.width / small.width
        w, h = np.ptp(cols) + 1, np.ptp(rows) + 1
        if w * h > 0.15 * mask.size:
            image = image.crop((int(max(0, cols[0] - .1 * w) * k),
                                int(max(0, rows[0] - .1 * h) * k),
                                int(min(image.width, (cols[-1] + .1 * w) * k)),
                                int(min(image.height, (rows[-1] + .1 * h) * k))))
    image.thumbnail((longest, longest))
    return image


def bundle(api):
    """(address, size) of the whole dataset's zip, using a single Kaggle request.

    Asking Kaggle for photos one by one gets an account limited after a few hundred.
    """
    from kagglesdk.competitions.types.competition_api_service import (
        ApiDownloadDataFilesRequest)

    request = ApiDownloadDataFilesRequest()
    request.competition_name = CONTEST
    with api.build_kaggle_client() as client:
        reply = client.competitions.competition_api_client.download_data_files(request)
        reply.close()
    return reply.url, int(reply.headers["content-length"])


def fetch(folder="data/hm", workers=8):
    """Write labels.csv and crops/{id}.jpg. Needs a Kaggle login that accepted the rules.

    Reads only the needed files out of the 31 GB zip.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    folder = Path(folder)
    crops = folder / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    url, size = bundle(api)
    archive = zipfile.ZipFile(io.BufferedReader(Remote(url, size), 1 << 22))
    if not (folder / "articles.csv").exists():
        archive.extract("articles.csv", folder)
    table = label(pd.read_csv(folder / "articles.csv", dtype=str))
    entries = {n.rsplit("/", 1)[-1]: archive.getinfo(n) for n in archive.namelist()
               if n.startswith("images/")}
    local = threading.local()

    def read(entry):
        """One file from the zip in one request, with its checksum verified."""
        if not hasattr(local, "file"):
            local.file = Remote(url, size)
        local.file.seek(entry.header_offset)
        raw = local.file.read(entry.compress_size + 30 + 1024)
        start = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
        body = raw[start:start + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            body = zlib.decompress(body, -15)
        if zlib.crc32(body) != entry.CRC:
            raise OSError("damaged download")
        return body

    def one(i):
        done = crops / f"{i}.jpg"
        if done.exists():
            return None
        if f"{i}.jpg" not in entries:
            return f"{i}: no photo in the dataset"
        try:
            image = trim(Image.open(io.BytesIO(read(entries[f"{i}.jpg"]))).convert("RGB"))
            image.save(crops / f"{i}.part", "JPEG", quality=92)
            (crops / f"{i}.part").rename(done)
        except Exception as e:  # name only: the message could hold the signed address
            return f"{i}: {type(e).__name__}"

    with ThreadPoolExecutor(workers) as pool:
        problems = [p for p in pool.map(one, table["id"]) if p]
    have = table["id"].map(lambda i: (crops / f"{i}.jpg").exists())
    table[have].to_csv(folder / "labels.csv", index=False)
    return int(have.sum()), problems
