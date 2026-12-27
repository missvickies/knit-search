"""Command line: knitsearch synth | eval | search | pool | attributes | photos | hm | train | describe | web"""

import argparse
import webbrowser
from pathlib import Path

import pandas as pd
from PIL import Image

from . import attributes, hm, photos, train, web
from .embed import EMBEDDERS, clip_model, load
from .evaluate import evaluate, pool
from .search import rank
from .synthetic import generate

OFFLINE = ["random", "color", "edges"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="knitsearch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument("--data", default="data/synthetic")
        return p

    p = command("synth", "make the placeholder dataset")
    p.add_argument("--patterns", type=int, default=600)
    p.add_argument("--queries", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)

    p = command("eval", "score models against labels.csv")
    p.add_argument("--models", nargs="+", choices=EMBEDDERS, default=OFFLINE)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--min-grade", type=int, default=3, help="lowest grade counted by recall")

    p = command("search", "find patterns that look like a photo")
    p.add_argument("photo")
    p.add_argument("--model", choices=EMBEDDERS, default="edges")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--sheet", help="also save the photo and results side by side")

    p = command("pool", "write pairs for a person to label")
    p.add_argument("--models", nargs="+", choices=EMBEDDERS, default=OFFLINE)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--out", default="to_label.csv")

    p = sub.add_parser("attributes", help="make a sweater label table from Fashionpedia")
    p.add_argument("source", help="a Fashionpedia instances_attributes JSON file")
    p.add_argument("--out", default="data/fashionpedia/train.csv")

    p = sub.add_parser("photos", help="download the Fashionpedia sweater photos, cropped")
    p.add_argument("--data", default="data/fashionpedia")

    p = sub.add_parser("hm", help="download H&M knitwear labels and photos from Kaggle")
    p.add_argument("--data", default="data/hm")

    p = sub.add_parser("train", help="train the attribute classifiers on those crops")
    p.add_argument("--data", default="data/fashionpedia")
    p.add_argument("--hm", help="also train on this folder from knitsearch hm")

    p = sub.add_parser("describe", help="guess a sweater's attributes from a photo")
    p.add_argument("--model", default="data/fashionpedia/model.joblib",
                   help="from knitsearch train; zero-shot is used where it has no answer")
    p.add_argument("photo", help="works best cropped to just the sweater")

    p = sub.add_parser("web", help="open a page where you can try photos")
    p.add_argument("--model", default="data/fashionpedia/model.joblib")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="don't open the page")

    a = parser.parse_args(argv)
    if a.command == "synth":
        generate(a.data, a.patterns, a.queries, a.seed)
        print(f"Wrote {a.patterns} patterns and {a.queries} queries to {a.data}")
    elif a.command == "eval":
        table, ceiling, scored = evaluate(a.data, a.models, a.split, a.k, a.min_grade)
        print(table.to_string(index=False, float_format="%.3f"))
        print(f"\n{a.split} split, {scored} queries with a relevant pattern. "
              f"Best possible recall@{a.k}: {ceiling:.3f}")
    elif a.command == "search":
        patterns = pd.read_csv(Path(a.data) / "patterns.csv", dtype={"id": str})
        paths = [Path(a.data) / i for i in patterns["image"]]
        index, scores = rank(a.model, [Path(a.photo)], paths, a.k)
        for i, score in zip(index[0], scores[0]):
            print(f"{score:.3f}  " + "  ".join(str(v) for v in patterns.iloc[i]))
        if a.sheet:
            tiles = [load(a.photo)] + [load(paths[i]) for i in index[0]]
            sheet = Image.new("RGB", (232 * len(tiles), 224), "white")
            for n, tile in enumerate(tiles):
                sheet.paste(tile, (232 * n, 0))
            sheet.save(a.sheet)
    elif a.command == "attributes":
        print(attributes.counts(attributes.prepare(a.source, a.out)))
        print(f"\nWrote {a.out}")
    elif a.command == "photos":
        folder = Path(a.data)
        print(f"Saved {photos.fetch(folder / 'train.csv', folder / 'crops')} new crops")
    elif a.command == "train":
        print(train.train(a.data, a.hm).to_string(index=False, float_format="%.2f"))
    elif a.command == "hm":
        count, problems = hm.fetch(a.data)
        print("\n".join([f"{count} H&M photos ready", *problems]))
    elif a.command == "describe":
        for g in train.guess(Path(a.photo), a.model):
            print(f"{g['group'] + ':':15}"
                  + ", ".join(f"{o['label']} {o['p']:.0%}" for o in g["options"])
                  + ("  (not sure)" if g["unsure"] else "")
                  + ("  [trained]" if g["trained"] else ""))
    elif a.command == "web":
        print("Loading the model...")
        clip_model()
        app = web.server(a.model, a.port)
        address = f"http://127.0.0.1:{a.port}"
        print(f"Open {address} (press Ctrl+C to stop)")
        if not a.no_browser:
            webbrowser.open(address)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped")
    else:
        pairs = pool(a.data, a.models, a.k)
        pairs.to_csv(a.out, index=False)
        print(f"Wrote {len(pairs)} pairs to {a.out}")


if __name__ == "__main__":
    main()
