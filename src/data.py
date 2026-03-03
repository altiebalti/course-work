from datasets import load_dataset, DatasetDict

LABEL_NAMES = {0: "sadness", 1: "joy", 2: "anger", 3: "fear"}
NUM_LABELS = len(LABEL_NAMES)

EMOTION_LABEL_MAP = {
    0: 0,   # sadness → sadness
    1: 1,   # joy → joy
    2: 1,   # love → joy
    3: 2,   # anger → anger
    4: 3,   # fear → fear
    5: -1,  # surprise → DISCARD
}

GOEMO_LABEL_MAP = {
    0: 1,   # admiration → joy
    1: 1,   # amusement → joy
    2: 2,   # anger → anger
    3: 2,   # annoyance → anger
    4: 1,   # approval → joy
    5: 1,   # caring → joy (was love)
    6: -1,  # confusion → DISCARD (was surprise)
    7: -1,  # curiosity → DISCARD (was surprise)
    8: 1,   # desire → joy (was love)
    9: 0,   # disappointment → sadness
    10: 2,  # disapproval → anger
    11: 2,  # disgust → anger
    12: 0,  # embarrassment → sadness
    13: 1,  # excitement → joy
    14: 3,  # fear → fear
    15: 1,  # gratitude → joy
    16: 0,  # grief → sadness
    17: 1,  # joy → joy
    18: 1,  # love → joy
    19: 3,  # nervousness → fear
    20: 1,  # optimism → joy
    21: 1,  # pride → joy
    22: -1, # realization → DISCARD (was surprise)
    23: 1,  # relief → joy
    24: 0,  # remorse → sadness
    25: 0,  # sadness → sadness
    26: -1, # surprise → DISCARD
    27: -1, # neutral → DISCARD
}

_GOEMO_PRIORITY = {2: 0, 3: 1, 0: 2, 1: 3}


def load_emotion_dataset():
    ds = load_dataset("dair-ai/emotion")

    def remap(example):
        example["label"] = EMOTION_LABEL_MAP[example["label"]]
        return example

    ds = ds.map(remap)
    ds = ds.filter(lambda x: x["label"] != -1)
    return ds


def load_goemotions_dataset():
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")

    def remap(example):
        mapped = set()
        for lbl in example["labels"]:
            m = GOEMO_LABEL_MAP[lbl]
            if m != -1:
                mapped.add(m)
        if not mapped:
            example["label"] = -1  # will be filtered out
        else:
            example["label"] = min(mapped, key=lambda x: _GOEMO_PRIORITY[x])
        return example

    ds = ds.map(remap)
    ds = ds.filter(lambda x: x["label"] != -1)
    ds = ds.remove_columns(["labels", "id"])
    return ds


def load_all_datasets():
    return {
        "emotion": load_emotion_dataset(),
        "goemotions": load_goemotions_dataset(),
    }
