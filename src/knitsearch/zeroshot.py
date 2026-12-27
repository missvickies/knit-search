"""Guess sweater attributes with CLIP and text prompts. Nothing here is trained."""

import numpy as np

from .embed import clip, clip_model, normalize

TEMPLATES = ["a photo of a person wearing {}.", "a photo of {}.", "a close-up photo of {}."]
# group: {our label: how to describe it to CLIP}
PROMPTS = {
    "type": {"sweater": "a pullover sweater", "cardigan": "an open-front or buttoned cardigan"},
    "neckline": {
        "crew": "a crew neck sweater", "v-neck": "a v-neck sweater",
        "high-neck": "a turtleneck sweater", "boat": "a boat neck sweater",
        "scoop": "a scoop neck sweater", "mock-neck": "a mock neck sweater",
        "henley": "a henley sweater with a short button placket",
        "shawl-collar": "a shawl collar sweater", "polo-collar": "a polo collar sweater"},
    "fit": {"tight": "a tight fitted sweater", "regular": "a regular fit sweater",
            "loose": "a loose oversized sweater"},
    "length": {"above-hip": "a short cropped sweater", "hip": "a hip-length sweater",
               "below-hip": "a long sweater that covers the thighs"},
    "pattern": {"plain": "a plain solid-colour sweater", "stripe": "a striped sweater",
                "colorwork": "a fair isle or argyle patterned sweater"},
    "sleeve": {"set-in": "a sweater with set-in sleeves",
               "drop-shoulder": "a sweater with dropped shoulders",
               "raglan": "a sweater with raglan sleeves",
               "dolman": "a sweater with batwing sleeves"},
    "sleeve_shape": {"straight": "a sweater with straight sleeves",
                     "puff": "a sweater with puff sleeves",
                     "balloon": "a sweater with balloon sleeves",
                     "bishop": "a sweater with bishop sleeves",
                     "bell": "a sweater with flared bell sleeves"},
    "sleeve_length": {"short": "a short-sleeved sweater",
                      "three-quarter": "a sweater with three-quarter sleeves",
                      "long": "a long-sleeved sweater"},
    "stitch": {"jersey": "a plain stockinette knit sweater", "rib": "a ribbed knit sweater",
               "cable": "a cable-knit sweater", "waffle": "a waffle-knit sweater",
               "bobble": "a bobble stitch sweater",
               "pointelle": "a pointelle knit sweater with small eyelets",
               "open-knit": "an open-knit mesh sweater",
               "brushed": "a fuzzy brushed knit sweater"},
    "thickness": {"chunky": "a thick chunky knit sweater",
                  "mid-weight": "a medium-weight knit sweater",
                  "fine": "a thin fine-gauge knit sweater"},
}
# Fashionpedia labels folded into the ones above.
MERGE = {"turtleneck": "high-neck", "high": "high-neck", "cowl": "high-neck",
         "oversized": "loose", "fair-isle": "colorwork", "argyle": "colorwork",
         "elbow": "short"}


def describe(images=None, vectors=None):
    """Per group, an (images, labels) table of probabilities in PROMPTS order.

    Pass CLIP vectors instead of images to skip encoding them again.
    """
    import open_clip
    import torch

    net, _, device = clip_model()
    photos = normalize(clip(images) if vectors is None else vectors)
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    with torch.inference_mode():
        scale = net.logit_scale.exp().item()
        out = {}
        for group, labels in PROMPTS.items():
            texts = []
            for phrase in labels.values():
                tokens = tokenize([t.format(phrase) for t in TEMPLATES]).to(device)
                each = normalize(net.encode_text(tokens).float().cpu().numpy())
                texts.append(each.mean(axis=0))
            logits = scale * photos @ normalize(texts).T
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[group] = e / e.sum(axis=1, keepdims=True)
    return out
