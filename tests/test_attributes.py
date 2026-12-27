import json

from knitsearch import attributes as at

NAMES = sorted({s for _, c in at.GROUPS.values() for v in c.values() for s in v})
CATS = ["sweater", "cardigan", "shirt, blouse", "neckline", "sleeve", "pants"]


def item(i, kind, box, *tags, image=1):
    return {"id": i, "image_id": image, "category_id": CATS.index(kind), "bbox": box,
            "attribute_ids": [NAMES.index(t) for t in tags]}


def dataset(*items):
    return {"categories": [{"id": i, "name": n} for i, n in enumerate(CATS)],
            "attributes": [{"id": i, "name": n} for i, n in enumerate(NAMES)],
            "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
            "annotations": list(items)}


def test_parts_are_joined_to_their_sweater():
    t = at.sweaters(dataset(
        item(1, "sweater", [0, 0, 100, 100], "oversized", "above-the-hip (length)"),
        item(2, "neckline", [40, 0, 20, 10], "turtle (neck)"),
        item(3, "sleeve", [0, 10, 20, 60], "raglan (sleeve)", "wrist-length"),
        item(4, "pants", [0, 100, 100, 100])))
    assert len(t) == 1
    r = t.iloc[0]
    assert (r.neckline, r.fit, r.length, r.sleeve, r.sleeve_length) == (
        "turtleneck", "oversized", "above-hip", "raglan", "long")
    assert r.pattern == ""


def test_layered_or_conflicting_labels_stay_unknown():
    t = at.sweaters(dataset(
        item(1, "cardigan", [0, 0, 100, 100], "loose (fit)", "tight (fit)"),
        item(2, "shirt, blouse", [20, 0, 60, 90]),
        item(3, "neckline", [40, 0, 20, 10], "v-neck")))
    assert t.iloc[0].neckline == "" and t.iloc[0].fit == ""


def test_writes_table_and_counts(tmp_path):
    source = tmp_path / "a.json"
    source.write_text(json.dumps(dataset(item(1, "sweater", [0, 0, 9, 9], "oversized"))))
    text = at.counts(at.prepare(source, tmp_path / "out" / "train.csv"))
    assert "oversized 1" in text and "1 sweaters in 1 photos" in text
    assert (tmp_path / "out" / "train.csv").exists()
