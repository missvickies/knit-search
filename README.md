# knit-search

Upload a photo of a sweater you like, get free knitting patterns that look like it.

**Status:** `describe` names a sweater's attributes from a photo, using classifiers trained
on Fashionpedia and H&M photos. Search works on synthetic placeholder images only: no real
patterns are included, and it doesn't use the attributes yet. Next steps are at the bottom.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest

knitsearch synth                       # make 600 patterns and 120 query photos
knitsearch eval                        # score the baselines on the dev split
knitsearch search data/synthetic/images/q0003.png --sheet results.png
```

Add the first real model, off-the-shelf CLIP (downloads weights on first run):

```bash
pip install -e ".[clip]"
knitsearch eval --models random color edges clip
```

Try photos in your browser (needs the CLIP install):

```bash
knitsearch web
```

Guess a sweater's attributes from the command line (needs the CLIP install). A trained
model is included, so this works straight away:

```bash
knitsearch describe my_photo.jpg       # crop to just the sweater first
```

To train it again yourself (this replaces the included model):

```bash
mkdir -p data/fashionpedia
curl -o data/fashionpedia/train.json https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json   # 542 MB
knitsearch attributes data/fashionpedia/train.json   # make the label table
knitsearch photos                      # download the Fashionpedia sweater crops
knitsearch train                       # train on them and print test scores

# Optional: more raglan, drop-shoulder and cable examples. Needs a Kaggle account that has
# accepted the H&M competition rules; check they allow your use.
pip install -e ".[hm]" && kaggle auth login
knitsearch hm && knitsearch train --hm data/hm
```

### The included model

`model.npz` holds only classifier weights and label names, no photos or descriptions. It was
trained on [Fashionpedia](https://fashionpedia.github.io/home/) (annotations CC BY 4.0) and on
Kaggle's [H&M dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations).
The H&M data has its own rules, reported to be non-commercial: check them before using this
model commercially.

It is weakest on sleeve construction in varied photos (3 of 20 raglans found on Fashionpedia,
against 37 of 55 on H&M store photos), and H&M never labels set-in sleeves.

## Baseline results

Synthetic data, dev split, 60 queries. Higher recall and NDCG are better.

| Model | recall@10 | NDCG@10 | Same yarn colour | Same background |
|---|---|---|---|---|
| random | 0.017 | 0.059 | 0.145 | 0.270 |
| color | 0.017 | 0.110 | 0.920 | 1.000 |
| edges | 0.212 | 0.406 | 0.175 | 0.297 |

The last two columns catch shortcuts. Colour matching returns results that look
plausible, with the same yarn and backdrop, yet finds similar *knitting* no more
often than chance on recall. A good model scores high on the first two columns
and stays near `random` on the last two.

These numbers check that the pipeline works. They say nothing about performance
on real photos.

## How similarity is graded

| Grade | Meaning |
|---|---|
| 3 | Same stitch texture, garment type, neckline and length |
| 2 | Same texture, one other difference |
| 1 | Same texture, two other differences |
| 0 | Different texture, or everything else differs |

Recall counts grade 3 only (change with `--min-grade`). NDCG uses every grade.
Yarn colour and background never affect the grade.

Tune on `dev`. Run `--split test` only for results you intend to report.

## Using real data

Put three files and the images in a folder, then pass `--data that/folder`:

- `patterns.csv`: `id, image` plus anything you want shown, such as `title, url`
- `queries.csv`: `id, image, split` where split is `dev` or `test`
- `labels.csv`: `query_id, pattern_id, grade`

`image` is a path relative to the folder. To create the labels, run
`knitsearch pool --data that/folder --models color edges clip -k 5`, fill in the
`grade` column by hand, and save it as `labels.csv`. Pairs nobody labelled count
as grade 0, so pool again and label the new pairs whenever you add a model.


## Layout

| File | Does |
|---|---|
| `synthetic.py` | Draws the placeholder sweaters and grades them |
| `embed.py` | Image to vector: random, colour, edges, CLIP |
| `zeroshot.py` | Guesses attributes with CLIP and text prompts |
| `photos.py` | Downloads and crops the Fashionpedia sweaters |
| `hm.py` | Labels and photos from the H&M Kaggle dataset |
| `web.py`, `page.html` | The local page for trying photos |
| `train.py` | Trains the attribute classifiers |
| `search.py` | Cosine nearest-neighbour search |
| `metrics.py` | Recall, NDCG, confidence intervals |
| `evaluate.py` | Benchmark table and the hand-labelling list |

## Next

1. Find a source of real patterns whose terms allow this use.
2. Rank patterns by shared attributes plus CLIP similarity, with little weight on sleeve
   construction, the least reliable attribute on varied photos.
3. Label 30-50 photos like the ones people will upload, as a separate test.
4. Label set-in sleeves in studio photos: H&M's descriptions never mention them.
5. Put a photo-upload demo online.
