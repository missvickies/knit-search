import pandas as pd
from PIL import Image

from knitsearch import hm


def test_reads_only_what_the_text_says():
    r = hm.read_text("Fine-knit polo-neck jumper with long raglan sleeves.")
    assert (r["neckline"], r["sleeve"], r["sleeve_length"], r["stitch"]) == (
        "high-neck", "raglan", "long", "jersey")
    r = hm.read_text("Jumper in a soft cable knit with a V-neck and dropped shoulders.")
    assert (r["neckline"], r["sleeve"], r["sleeve_length"], r["stitch"]) == (
        "v-neck", "drop-shoulder", "", "cable")


def test_one_photo_per_product_except_rare_styles():
    def article(i, product, text):
        return {"article_id": i, "product_code": product, "detail_desc": text,
                "product_type_name": "Sweater", "garment_group_name": "Knitwear",
                "index_group_name": "Ladieswear", "graphical_appearance_name": "Solid"}
    t = hm.label(pd.DataFrame(
        [article(f"0{i}", "a", "Plain jumper.") for i in range(3)]
        + [article(f"1{i}", "b", "Raglan sleeves.") for i in range(5)]))
    assert t["product"].value_counts().to_dict() == {"b": 3, "a": 1}


def test_trim_removes_studio_background():
    image = Image.new("RGB", (600, 900), (235, 235, 235))
    image.paste((40, 40, 60), (150, 200, 450, 600))
    w, h = hm.trim(image).size
    assert 330 <= w <= 390 and 440 <= h <= 520
    assert hm.trim(Image.new("RGB", (300, 300), "white")).size == (300, 300)
