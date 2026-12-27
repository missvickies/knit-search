from knitsearch import attributes as at
from knitsearch import zeroshot as z


def test_merged_labels_exist_on_both_sides():
    known = {label for _, choices in at.GROUPS.values() for label in choices}
    prompts = {label for labels in z.PROMPTS.values() for label in labels}
    assert set(z.MERGE) <= known
    assert set(z.MERGE.values()) <= prompts
