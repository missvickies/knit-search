import numpy as np
import pandas as pd
from PIL import Image

from knitsearch import photos, train


def test_one_photo_never_crosses_splits():
    images = [f"{i // 2}.jpg" for i in range(400)]
    part = train.split(images)
    assert set(part) == {"train", "dev", "test"}
    assert all(part[i] == part[i + 1] for i in range(0, 400, 2))


def test_rare_labels_become_unknown_and_related_ones_merge():
    y = train.clean(pd.Series(["crew"] * 80 + ["turtleneck"] * 50 + ["high"] * 40
                              + ["off-shoulder"] * 5 + [np.nan]))
    assert set(y) == {"crew", "high-neck", ""}
    assert (y == "high-neck").sum() == 90 and (y == "").sum() == 6


def test_crop_adds_margin_and_stays_inside():
    image = Image.new("RGB", (200, 200))
    assert photos.crop(image, 50, 50, 100, 100).size == (120, 120)
    assert photos.crop(image, 0, 0, 200, 200).size == (200, 200)


def test_saved_model_answers_like_the_original(tmp_path):
    r = np.random.default_rng(0)
    x = r.normal(size=(90, 5))
    models = {}
    for group, n in (("two", 2), ("three", 3)):
        y = np.array(["a", "b", "c"])[np.arange(90) % n]
        models[group] = {"view": "whole", "model": train.make_pipeline(
            train.StandardScaler(), train.LogisticRegression()).fit(x, y)}
    train.save(models, tmp_path / "m.npz")
    got = train.predict(tmp_path / "m.npz", {"whole": x[:1]})
    for group, m in models.items():
        assert np.allclose(list(got[group].values()), m["model"].predict_proba(x[:1])[0])
