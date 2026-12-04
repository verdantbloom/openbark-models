"""Dog-level train/test split so no dog appears in both sets."""
import random

def split_by_dog(records, test_frac=0.2, seed=0):
    dogs = sorted({r["dog_id"] for r in records})
    random.Random(seed).shuffle(dogs)
    test = set(dogs[: max(1, int(len(dogs) * test_frac))])
    return ([r for r in records if r["dog_id"] not in test],
            [r for r in records if r["dog_id"] in test])
