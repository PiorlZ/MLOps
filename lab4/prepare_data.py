import hashlib
import json
from pathlib import Path
import random
from datasets import load_dataset

SEED = 42
DATASET_ID = "s-nlp/ru_paradetox"
INSTRUCTION = (
    "Перепиши следующий комментарий в нейтральном и вежливом тоне, "
    "сохранив исходный смысл. Верни только переписанный текст без пояснений и кавычек:\n"
)

def deduplicate_pairs(split_data, forbidden_toxic=None):
    seen = set() if forbidden_toxic is None else set(forbidden_toxic)
    rows = []
    for item in split_data:
        tox = (item["ru_toxic_comment"] or "").strip()
        neu = (item["ru_neutral_comment"] or "").strip()
        if not tox or not neu:
            continue
        if tox.lower() == neu.lower():
            continue
        key = tox.lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append({"toxic": tox, "neutral": neu})
    return rows, seen

def to_chat_record(row, idx, split_name):
    return {
        "id": f"{split_name}_{idx:04d}",
        "toxic": row["toxic"],
        "neutral": row["neutral"],
        "prompt": [{"role": "user", "content": INSTRUCTION + row["toxic"]}],
        "completion": [{"role": "assistant", "content": row["neutral"]}],
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(DATASET_ID)
    rng = random.Random(SEED)

    train_pool, train_seen = deduplicate_pairs(ds["train"])
    rng.shuffle(train_pool)
    train_rows = train_pool[:800]

    val_pool, _ = deduplicate_pairs(ds["validation"], forbidden_toxic=train_seen)
    rng.shuffle(val_pool)
    val_rows = val_pool[:150]
    test_rows = val_pool[150:300]

    splits = {"train": train_rows, "val": val_rows, "test": test_rows}
    meta = {"dataset_id": DATASET_ID, "seed": SEED, "splits": {}}
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(rows):
                f.write(json.dumps(to_chat_record(r, idx, name), ensure_ascii=False) + "\n")
        meta["splits"][name] = {"count": len(rows), "sha256": sha256_file(path)}

    # Verify zero leakage
    s_train = {r["toxic"].lower() for r in train_rows}
    s_val = {r["toxic"].lower() for r in val_rows}
    s_test = {r["toxic"].lower() for r in test_rows}
    assert len(s_train & s_val) == 0
    assert len(s_train & s_test) == 0
    assert len(s_val & s_test) == 0

    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
