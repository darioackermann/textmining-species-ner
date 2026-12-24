import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
from pathlib import Path
import zipfile

LABEL_NAMES = ["O", "B-SPECIES", "I-SPECIES"]
LABEL2ID = {label: i for i, label in enumerate(LABEL_NAMES)}
ID2LABEL = dict(enumerate(LABEL_NAMES))
SPLITS = {"train": "train.tsv", "validation": "devel.tsv", "test": "test.tsv"}
DATASETS = {
    "linnaeus": ("cambridgeltl/linnaeus", "data/linnaeus.zip", "linnaeus"),
    "s800": ("spyysalo/species_800", "data/s800.zip", "s800"),
}
CHECKPOINTS = {
    "bert": "bert-base-cased",
    "biobert": "dmis-lab/biobert-base-cased-v1.2",
}


# 1. Load datasets
def normalize_bio(tags):
    result = []
    repairs = 0
    for tag in tags:
        if tag not in LABEL_NAMES:
            raise ValueError(f"Unknown BIO label: {tag!r}")
        if tag == "I-SPECIES" and (not result or result[-1] == "O"):
            tag = "B-SPECIES"
            repairs += 1
        result.append(tag)
    return result, repairs


def read_iob(lines):
    rows, tokens, tags = [], [], []
    total_repairs = 0

    def flush():
        nonlocal tokens, tags, total_repairs
        if not tokens:
            return
        clean_tags, repairs = normalize_bio(tags)
        total_repairs += repairs
        rows.append({
            "id": str(len(rows)),
            "tokens": tokens,
            "ner_tags": [LABEL2ID[t] for t in clean_tags],
        })
        tokens, tags = [], []

    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            flush()
            continue
        fields = line.split("\t")
        if len(fields) < 2:
            raise ValueError(f"Expected token and tag: {line!r}")
        token, tag = fields[0], fields[1].strip()
        prefix = tag.split("-", 1)[0].upper()
        if prefix not in ("O", "B", "I"):
            raise ValueError(f"Unexpected label {tag!r}")
        tokens.append(token)
        tags.append("O" if prefix == "O" else f"{prefix}-SPECIES")
    flush()
    return rows, total_repairs


def load_corpus(name):
    from huggingface_hub import hf_hub_download

    repo, archive, folder = DATASETS[name]
    path = Path(hf_hub_download(repo_id=repo, filename=archive, repo_type="dataset"))
    print(f"Loaded {repo}: {archive}", flush=True)
    data, repairs = {}, {}
    with zipfile.ZipFile(path) as z:
        for split, filename in SPLITS.items():
            wanted = f"{folder}/{filename}"
            matches = [
                p for p in z.namelist()
                if p == wanted or p.endswith("/" + wanted)
            ]
            if not matches:
                matches = [
                    p for p in z.namelist()
                    if Path(p).name == filename and "__MACOSX" not in p
                ]
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely find {wanted}: {matches}")
            lines = z.read(matches[0]).decode("utf-8-sig").splitlines()
            data[split], repairs[split] = read_iob(lines)
            if not data[split]:
                raise ValueError(f"Empty {name}/{split}")
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return data, repairs, {"repo": repo, "archive": archive, "sha256": fingerprint}


# 2. data statistics and evaluation
def entity_spans(tags):
    clean, _ = normalize_bio(tags)
    spans, start = [], None
    for i, tag in enumerate(clean + ["O"]):
        if tag in ("O", "B-SPECIES") and start is not None:
            spans.append((start, i))
            start = None
        if tag == "B-SPECIES":
            start = i
    return spans


def gold_tags(row):
    return [ID2LABEL[tag] for tag in row["ner_tags"]]


def mention_key(tokens, start, end):
    return tuple(token.casefold() for token in tokens[start:end])


def training_vocabulary(rows):
    return {
        mention_key(row["tokens"], start, end)
        for row in rows
        for start, end in entity_spans(gold_tags(row))
    }


def evaluate_predictions(rows, predicted_tags, seen_names=frozenset()):

    if len(rows) != len(predicted_tags):
        raise ValueError("Different number of sentences in gold and predictions.")
    tp = fp = fn = repaired = correct_tokens = total_tokens = 0
    counts = Counter()

    for row, pred in zip(rows, predicted_tags):
        gold = gold_tags(row)
        if len(gold) != len(pred):
            raise ValueError(f"Token count mismatch in sentence {row['id']}.")
        pred, n = normalize_bio(pred)
        repaired += n
        gold_spans = set(entity_spans(gold))
        pred_spans = set(entity_spans(pred))
        tp = tp +  len(gold_spans & pred_spans)
        fp = fp +  len(pred_spans - gold_spans)
        fn = fn + len(gold_spans - pred_spans)
        correct_tokens = correct_tokens + sum(g == p for g, p in zip(gold, pred))
        total_tokens = total_tokens + len(gold)

        for start, end in gold_spans:
            group = "seen" if mention_key(row["tokens"], start, end) in seen_names else "unseen"
            counts[group + "_gold"] += 1
            if (start, end) in pred_spans:
                counts[group + "_correct"] += 1

    def div(a, b):
        if b == 0:
            return 0.0
        else :
            return a / b

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "accuracy": div(correct_tokens, total_tokens),
        "seen_recall": div(counts["seen_correct"], counts["seen_gold"]),
        "unseen_recall": div(counts["unseen_correct"], counts["unseen_gold"]),
        "seen_gold": counts["seen_gold"],
        "unseen_gold": counts["unseen_gold"],
        "seen_correct": counts["seen_correct"],
        "unseen_correct": counts["unseen_correct"],
        "tp": tp, "fp": fp, "fn": fn,
        "repaired_predicted_I": repaired,
    }


def dataset_stats(name, split, rows, repairs):
    tags = Counter(tag for row in rows for tag in gold_tags(row))
    lengths = [end - start for row in rows for start, end in entity_spans(gold_tags(row))]
    return {
        "dataset": name, "split": split, "sentences": len(rows),
        "tokens": sum(len(row["tokens"]) for row in rows),
        "entity_mentions": len(lengths),
        "unique_mentions": len(training_vocabulary(rows)),
        "mean_entity_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "multi_token_pct": 100 * sum(n > 1 for n in lengths) / len(lengths) if lengths else 0.0,
        "O": tags["O"], "B": tags["B-SPECIES"], "I": tags["I-SPECIES"],
        "repaired_gold_I": repairs,
    }


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_stats(corpora, repairs, out):
    stats = [
        dataset_stats(name, split, rows, repairs[name][split])
        for name, corpus in corpora.items()
        for split, rows in corpus.items()
    ]
    write_csv(out / "data_statistics.csv", stats)

    overlaps = []
    for source, source_data in corpora.items():
        seen = training_vocabulary(source_data["train"])
        train_sentences = {tuple(r["tokens"]) for r in source_data["train"]}
        for target, target_data in corpora.items():
            test = target_data["test"]
            target_names = training_vocabulary(test)
            overlap = len(seen & target_names)
            overlaps.append({
                "train_dataset": source, "test_dataset": target,
                "train_unique_mentions": len(seen),
                "test_unique_mentions": len(target_names),
                "shared_unique_mentions": overlap,
                "unseen_unique_mentions": len(target_names - seen),
                "test_sentences_identical_to_train": sum(
                    tuple(r["tokens"]) in train_sentences for r in test
                ),
            })
    write_csv(out / "overlap_statistics.csv", overlaps)


# 3. labels
def align_labels_with_tokens(labels, word_ids):
    aligned = []
    previous_word = None
    for word_id in word_ids:
        if word_id is None or word_id == previous_word:
            aligned.append(-100)
        else:
            aligned.append(labels[word_id])
        previous_word = word_id
    return aligned


def sentence_chunks(tokens, tokenizer, max_length):
    whole = tokenizer(tokens, is_split_into_words=True, truncation=False, verbose=False)
    if len(whole["input_ids"]) <= max_length:
        return [(0, len(tokens), whole)]

    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    piece_counts = Counter(w for w in whole.word_ids() if w is not None)
    boundaries, start, used = [], 0, 0
    for i in range(len(tokens)):
        pieces = piece_counts[i]
        if not pieces:
            raise ValueError(f"Tokenizer dropped a word: {tokens[i]!r}")
        if pieces > budget:
            raise ValueError(f"One word exceeds the subword budget: {tokens[i]!r}")
        if used + pieces > budget:
            boundaries.append((start, i))
            start, used = i, 0
        used += pieces
    boundaries.append((start, len(tokens)))
    return [
        (start, end, tokenizer(tokens[start:end], is_split_into_words=True,
                               truncation=False, verbose=False))
        for start, end in boundaries
    ]


def encode_split(rows, tokenizer, max_length):
    from datasets import Dataset

    features, metadata = [], []
    for sentence_index, row in enumerate(rows):
        for start, end, encoded in sentence_chunks(row["tokens"], tokenizer, max_length):
            labels = align_labels_with_tokens(row["ner_tags"][start:end], encoded.word_ids())
            if len(encoded["input_ids"]) > max_length:
                raise ValueError("Chunk too long.")
            if sum(label != -100 for label in labels) != end - start:
                raise ValueError(f"Missing original words in sentence {sentence_index}.")
            features.append({**dict(encoded), "labels": labels})
            metadata.append((sentence_index, start, end))
    return Dataset.from_list(features), metadata


def decode_predictions(prediction_ids, encoded_dataset, metadata, rows):
    import numpy as np

    if isinstance(prediction_ids, tuple):
        prediction_ids = prediction_ids[0]
    prediction_ids = np.asarray(prediction_ids)
    if prediction_ids.ndim == 3:
        prediction_ids = prediction_ids.argmax(axis=-1)
    if len(prediction_ids) != len(metadata):
        raise ValueError("Prediction/chunk count mismatch.")

    predictions = [[None] * len(row["tokens"]) for row in rows]
    for i, (sentence_index, start, end) in enumerate(metadata):
        labels = encoded_dataset[i]["labels"]
        word_predictions = [
            ID2LABEL[int(p)]
            for p, label in zip(prediction_ids[i], labels)
            if label != -100
        ]
        if len(word_predictions) != end - start:
            raise ValueError("Prediction/word count mismatch.")
        predictions[sentence_index][start:end] = word_predictions

    if any(tag is None for sentence in predictions for tag in sentence):
        raise ValueError("Some original tokens have no prediction.")
    return predictions


def check_seqeval(rows, predictions, results):
    from seqeval.metrics import precision_score, recall_score, f1_score
    from seqeval.scheme import IOB2

    gold = [gold_tags(row) for row in rows]
    pred = [normalize_bio(tags)[0] for tags in predictions]
    for key, scorer in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
        value = scorer(gold, pred, mode="strict", scheme=IOB2, zero_division=0)
        if abs(value - results[key]) > 1e-8:
            raise AssertionError(f"Exact-span {key} disagrees with seqeval: {value} vs {results[key]}")


# 4. Fine-tune and evaluate on both datasets
def train_and_evaluate(model_name, source, corpora, encoded, tokenizer, seed, args, out):
    import torch
    from transformers import (
        AutoModelForTokenClassification, DataCollatorForTokenClassification,
        Trainer, TrainingArguments, set_seed,
    )

    set_seed(seed)
    checkpoint = CHECKPOINTS[model_name]
    run_dir = out / f"{model_name}_train_{source}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_ds, _ = encoded[source]["train"]
    val_ds, val_meta = encoded[source]["validation"]
    val_rows = corpora[source]["validation"]
    seen = training_vocabulary(corpora[source]["train"])

    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, num_labels=len(LABEL_NAMES), id2label=ID2LABEL, label2id=LABEL2ID
    )
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def preprocess_logits(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits.argmax(dim=-1)

    def compute_metrics(eval_preds):
        predictions, _ = eval_preds
        word_predictions = decode_predictions(predictions, val_ds, val_meta, val_rows)
        metrics = evaluate_predictions(val_rows, word_predictions, seen)
        return {key: metrics[key] for key in ("precision", "recall", "f1", "accuracy")}

    cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=1 if args.smoke else args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
        fp16=cuda,
        dataloader_pin_memory=cuda,
        logging_steps=50,
        report_to="none",
        eval_accumulation_steps=16,
        push_to_hub=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
        processing_class=tokenizer,
    )
    print(f"\nTraining {model_name} on {source} (seed={seed})", flush=True)
    trainer.train()
    trainer.save_model(str(run_dir / "best_model"))
    tokenizer.save_pretrained(str(run_dir / "best_model"))


    trainer.compute_metrics = None
    for target, target_corpus in corpora.items():
        test_rows = target_corpus["test"]
        test_ds, test_meta = encoded[target]["test"]
        test_output = trainer.predict(test_ds)
        preds = decode_predictions(test_output.predictions, test_ds, test_meta, test_rows)
        metrics = evaluate_predictions(test_rows, preds, seen)
        check_seqeval(test_rows, preds, metrics)

        result = {
            "model": model_name, "seed": seed,
            "train_dataset": source, "test_dataset": target,
            "setting": "in-domain" if source == target else "cross-domain",
            **metrics,
        }
        predictions_path = run_dir / f"predictions_{target}.jsonl"
        write_jsonl(predictions_path, [
            {
                "id": row["id"], "tokens": row["tokens"], "gold": gold_tags(row),
                "predicted": normalize_bio(pred)[0], "predicted_raw": pred,
            }
            for row, pred in zip(test_rows, preds)
        ])
        save_result(out, result)
        print(f"{model_name}: {source} -> {target} | "
              f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
              f"F1={metrics['f1']:.4f}", flush=True)

    del trainer, model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()


def save_result(out, result):
    path = out / "metrics.csv"
    keys = ("model", "seed", "train_dataset", "test_dataset")
    previous = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            previous = list(csv.DictReader(file))
    previous = [
        row for row in previous
        if any(str(row[key]) != str(result[key]) for key in keys)
    ]
    write_csv(path, previous + [result])


# 5. pipeline
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=["bert"])
    parser.add_argument("--train-on", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 8 <= args.max_length <= 512:
        parser.error("Use positive epochs/batch-size and max-length from 8 to 512.")
    return args


def main():
    args = parse_args()
    out = args.output.with_name(args.output.name + "_smoke") if args.smoke else args.output
    out.mkdir(parents=True, exist_ok=True)
    corpora, repairs, provenance = {}, {}, {}
    for name in DATASETS:
        corpora[name], repairs[name], provenance[name] = load_corpus(name)
    save_stats(corpora, repairs, out)
    (out / "data_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    data_dir = out / "data"
    data_dir.mkdir(exist_ok=True)
    for name, corpus in corpora.items():
        for split, rows in corpus.items():
            write_jsonl(data_dir / f"{name}_{split}.jsonl", rows)

    if args.stats_only:
        print(f"Data statistics saved to {out.resolve()}")
        return

    from transformers import AutoTokenizer
    import torch
    import transformers

    print(f"PyTorch {torch.__version__}; Transformers {transformers.__version__}", flush=True)
    config = vars(args).copy()
    config["output"] = str(out)
    config["models"] = {name: CHECKPOINTS[name] for name in args.models}
    config["torch_version"] = torch.__version__
    config["transformers_version"] = transformers.__version__
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for model_name in args.models:
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINTS[model_name], use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("word_ids() requires a fast tokenizer.")

        encoded = {
            name: {
                split: encode_split(rows, tokenizer, args.max_length)
                for split, rows in corpus.items()
                if split == "test" or name in args.train_on
            }
            for name, corpus in corpora.items()
        }
        for source in args.train_on:
            for seed in args.seeds:
                train_and_evaluate(model_name, source, corpora, encoded, tokenizer, seed, args, out)
    print(f"Finished. Results: {out.resolve() / 'metrics.csv'}")


if __name__ == "__main__":
    main()


