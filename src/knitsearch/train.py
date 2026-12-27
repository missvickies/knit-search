"""Train one small classifier per attribute group on frozen CLIP vectors.

Settings are chosen on dev. Test is scored once per run, for reporting only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .embed import clip, load_full, normalize
from .zeroshot import MERGE, PROMPTS, describe

GROUPS = ["type", "neckline", "fit", "length", "pattern", "sleeve", "sleeve_length"]
MODEL = Path(__file__).with_name("model.npz")  # the one that comes with the code
RARE = 60  # labels with fewer examples are treated as unknown
STRENGTHS = [0.0001, 0.001, 0.01, 0.1]


def features(paths):
    """CLIP vectors of the whole crop and of its top half, where necks and shoulders are."""
    def top(path):
        image = load_full(path)
        return image.crop((0, 0, image.width, max(1, image.height // 2)))

    whole = normalize(clip(paths))
    upper = normalize(clip([top(p) for p in paths]))
    return {"whole": whole, "whole+top": np.hstack([whole, upper])}


def split(images, seed=0):
    """train/dev/test 70/15/15. Sweaters from one photo always stay together."""
    names = np.array(sorted(set(images)))
    np.random.default_rng(seed).shuffle(names)
    a, b = int(0.7 * len(names)), int(0.85 * len(names))
    where = {n: "train" if i < a else "dev" if i < b else "test" for i, n in enumerate(names)}
    return np.array([where[i] for i in images])


def clean(column):
    """Merge related labels and blank out rare ones."""
    y = column.fillna("").replace(MERGE)
    n = y.value_counts()
    return y.where(y.map(n) >= RARE, "").to_numpy(dtype=str)


def macro(y, guess):
    return f1_score(y, guess, labels=sorted(set(y)), average="macro", zero_division=0)


def source(folder, table, photo):
    """One dataset: its labels, CLIP vectors (cached) and split, by the `photo` column."""
    folder = Path(folder)
    table = pd.read_csv(folder / table, dtype={"id": str, photo: str})
    cache = folder / "clip.npz"
    if cache.exists() and np.array_equal(np.load(cache)["id"].astype(str), table["id"]):
        saved = np.load(cache)
        x = {k: saved[k] for k in ("whole", "whole+top")}
    else:
        x = features([folder / "crops" / f"{i}.jpg" for i in table["id"]])
        np.savez(cache, id=table["id"].to_numpy(dtype=str), **x)
    return {"table": table, "x": x, "part": split(table[photo])}


def train(folder, hm=None, out=MODEL):
    """Fit, compare with zero-shot, save, and return test results for each dataset.

    With H&M data, each group picks how much weight it gets (0 is none) by the average
    dev score across the datasets that label that group.
    """
    data = {"fashionpedia": source(folder, "train.csv", "image")}
    if hm:
        data["h&m"] = source(hm, "labels.csv", "product")
    x = {v: np.vstack([d["x"][v] for d in data.values()]) for v in ("whole", "whole+top")}
    part = np.concatenate([d["part"] for d in data.values()])
    origin = np.concatenate([[n] * len(d["table"]) for n, d in data.items()])
    table = pd.concat([d["table"] for d in data.values()], ignore_index=True)
    zero = describe(vectors=x["whole"])
    models, rows = {}, []
    for group in GROUPS + (["stitch"] if hm else []):
        y = clean(table[group])
        fit = (part == "train") & (y != "")
        names = np.array(list(PROMPTS[group]))
        guess = np.empty(len(y), dtype=object)
        dev, test = {}, {}
        for n in data:
            here = (origin == n) & (y != "")
            if len(set(y[here])) < 2:
                continue
            dev[n], test[n] = here & (part == "dev"), here & (part == "test")
            keep = np.isin(names, y[here])  # only offer zero-shot the labels being scored
            guess[here] = names[keep][zero[group][here][:, keep].argmax(axis=1)]
        weights = [0, 0.3, 1] if len(dev) == 2 else [1]

        def attempt(view, c, weight):
            w = np.where(origin == "h&m", weight, 1.0)
            use = fit & (w > 0)
            m = make_pipeline(StandardScaler(), LogisticRegression(
                C=c, class_weight="balanced", max_iter=2000)).fit(
                    x[view][use], y[use], logisticregression__sample_weight=w[use])
            scores = {n: macro(y[d], m.predict(x[view][d])) for n, d in dev.items()}
            return scores, view, c, weight, m

        tries = Parallel(n_jobs=4, prefer="threads")(
            delayed(attempt)(v, c, w) for v in x for c in STRENGTHS for w in weights)
        best = max(tries, key=lambda t: np.mean(list(t[0].values())))
        alone = max((t for t in tries if t[3] == weights[0]),
                    key=lambda t: t[0].get("fashionpedia", 0))
        if np.mean(list(best[0].values())) > np.mean([macro(y[d], guess[d])
                                                      for d in dev.values()]):
            models[group] = {"view": best[1], "model": best[4]}
        for n, t in test.items():
            said, before = [m[4].predict(x[m[1]][t]) for m in (best, alone)]
            row = {"group": group, "tested on": n, "n": int(t.sum()), "h&m weight": best[3],
                   "F1 zero-shot": macro(y[t], guess[t].astype(str))}
            if len(dev) == 2:
                row["F1 without h&m"] = macro(y[t], before)
            row |= {"F1": macro(y[t], said), "acc": accuracy_score(y[t], said),
                    "found": ", ".join(f"{k} {np.sum(said[y[t] == k] == k)}/{np.sum(y[t] == k)}"
                                       for k in sorted(set(y[t])))}
            if len(dev) == 2:
                row["found without h&m"] = ", ".join(
                    f"{k} {np.sum(before[y[t] == k] == k)}/{np.sum(y[t] == k)}"
                    for k in sorted(set(y[t])))
            rows.append(row)
    save(models, out)
    return pd.DataFrame(rows)


def save(models, path):
    """Write the classifiers as plain numbers: unlike a pickle, safe to open and share."""
    out = {}
    for group, m in models.items():
        scale, fit = [step for _, step in m["model"].steps]
        out |= {f"{group}/view": m["view"], f"{group}/labels": fit.classes_.astype(str),
                f"{group}/mean": scale.mean_, f"{group}/scale": scale.scale_,
                f"{group}/weights": fit.coef_, f"{group}/bias": fit.intercept_}
    np.savez_compressed(path, **out)


def predict(model_file, x):
    """Per trained group, {label: probability} for the first photo in x."""
    out = {}
    with np.load(model_file, allow_pickle=False) as m:
        for group in dict.fromkeys(k.split("/")[0] for k in m.files):
            view, labels, mean, scale, weights, bias = [
                m[f"{group}/{k}"] for k in ("view", "labels", "mean", "scale", "weights", "bias")]
            score = weights @ ((x[str(view)][0] - mean) / scale) + bias
            if len(labels) == 2:  # stored as one score, for the second label
                score = np.array([0, score[0]])
            e = np.exp(score - score.max())
            out[group] = dict(zip(labels.tolist(), (e / e.sum()).tolist()))
    return out


def guess(photo, model_file):
    """Everything known about one photo (a path or an open image), best option first."""
    x = features([photo])
    groups = {g: dict(zip(PROMPTS[g], table[0]))
              for g, table in describe(vectors=x["whole"]).items()}
    trained = predict(model_file, x) if Path(model_file).exists() else {}
    out = []
    for group, options in (groups | trained).items():
        ranked = sorted(options.items(), key=lambda o: -o[1])
        out.append({"group": group, "trained": group in trained,
                    "unsure": bool(ranked[0][1] < 0.6),
                    "options": [{"label": str(k), "p": float(p)} for k, p in ranked]})
    return out
