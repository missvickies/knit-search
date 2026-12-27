"""Turn Fashionpedia annotations into one row of attribute labels per sweater.

Fashionpedia labels necklines and sleeves as separate boxes. This matches each one to
the sweater it belongs to. A blank means "not known", not "doesn't have it".
Attribute names come from the Fashionpedia ontology (CC BY 4.0).
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

SWEATERS = {"sweater", "cardigan"}
# Garments that can also own a neckline or sleeve.
TOPS = SWEATERS | {"shirt, blouse", "top, t-shirt, sweatshirt", "jacket", "vest", "coat",
                   "dress", "jumpsuit", "cape"}
# group: (where Fashionpedia puts the label, {our label: Fashionpedia names})
GROUPS = {
    "neckline": ("neckline", {
        "crew": ["crew (neck)", "round (neck)"],
        "v-neck": ["v-neck"],
        "turtleneck": ["turtle (neck)"],
        "high": ["high (neck)"],
        "cowl": ["cowl (neck)"],
        "boat": ["boat (neck)"],
        "scoop": ["scoop (neck)", "u-neck"],
        "off-shoulder": ["off-the-shoulder"]}),
    "fit": ("garment", {
        "tight": ["tight (fit)"], "regular": ["regular (fit)"],
        "loose": ["loose (fit)"], "oversized": ["oversized"]}),
    "length": ("garment", {
        "above-hip": ["above-the-hip (length)"], "hip": ["hip (length)"],
        "below-hip": ["micro (length)", "mini (length)", "above-the-knee (length)"]}),
    "pattern": ("garment", {
        "plain": ["plain (pattern)"], "stripe": ["stripe"],
        "fair-isle": ["fair isle"], "argyle": ["argyle"]}),
    "sleeve": ("sleeve", {
        "set-in": ["set-in sleeve"], "drop-shoulder": ["dropped-shoulder sleeve"],
        "raglan": ["raglan (sleeve)"], "dolman": ["dolman (sleeve), batwing (sleeve)"],
        "bishop": ["bishop (sleeve)"], "bell": ["bell (sleeve)"],
        "puff": ["puff (sleeve)"]}),
    "sleeve_length": ("sleeve", {
        "sleeveless": ["sleeveless"], "short": ["short (length)"],
        "elbow": ["elbow-length"], "three-quarter": ["three quarter (length)"],
        "long": ["wrist-length"]}),
}


def pick(names, choices):
    """The one label that applies, or "" when none or several do."""
    hits = [label for label, sources in choices.items() if names & set(sources)]
    return hits[0] if len(hits) == 1 else ""


def owner(part, garments):
    """The only garment whose box holds the middle of this part, else None."""
    x, y, w, h = part["bbox"]
    cx, cy = x + w / 2, y + h / 2
    hits = [g for g in garments
            if g["bbox"][0] <= cx <= g["bbox"][0] + g["bbox"][2]
            and g["bbox"][1] <= cy <= g["bbox"][1] + g["bbox"][3]]
    return hits[0]["id"] if len(hits) == 1 else None


def sweaters(annotations):
    """One row per sweater or cardigan: its image, box and labels."""
    category = {c["id"]: c["name"] for c in annotations["categories"]}
    attribute = {a["id"]: a["name"] for a in annotations["attributes"]}
    known = set(attribute.values())
    missing = {s for _, choices in GROUPS.values() for v in choices.values() for s in v} - known
    if missing:
        raise SystemExit(f"Not in this file's attribute list: {sorted(missing)}")
    files = {i["id"]: i["file_name"] for i in annotations["images"]}
    by_image = defaultdict(list)
    for a in annotations["annotations"]:
        by_image[a["image_id"]].append(a)

    rows = []
    for image, items in by_image.items():
        garments = [a for a in items if category[a["category_id"]] in TOPS]
        names = defaultdict(lambda: defaultdict(set))
        for a in items:
            kind = category[a["category_id"]]
            tags = {attribute[t] for t in a.get("attribute_ids") or []}
            if kind in SWEATERS:
                names[a["id"]]["garment"] |= tags
            elif kind in ("neckline", "sleeve"):
                names[owner(a, garments)][kind] |= tags
        for g in garments:
            kind = category[g["category_id"]]
            if kind in SWEATERS:
                x, y, w, h = g["bbox"]
                rows.append({"id": g["id"], "image": files[image], "x": x, "y": y,
                             "w": w, "h": h, "type": kind}
                            | {group: pick(names[g["id"]][source], choices)
                               for group, (source, choices) in GROUPS.items()})
    return pd.DataFrame(rows, columns=["id", "image", "x", "y", "w", "h", "type", *GROUPS])


def counts(table):
    """How many sweaters carry each label, rarest visible at a glance."""
    lines = [f"{len(table)} sweaters in {table['image'].nunique()} photos"]
    for group in ["type", *GROUPS]:
        seen = table[group].replace("", "(unknown)").value_counts()
        labels = GROUPS[group][1] if group in GROUPS else sorted(SWEATERS)
        parts = [f"{n} {seen.get(n, 0)}" for n in labels]
        lines.append(f"{group}: " + ", ".join(parts) + f", unknown {seen.get('(unknown)', 0)}")
    return "\n".join(lines)


def prepare(source, out):
    table = sweaters(json.loads(Path(source).read_text()))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return table
