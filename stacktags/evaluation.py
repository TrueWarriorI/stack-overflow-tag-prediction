import hashlib
import json
from collections import Counter

import numpy as np

from .data import read_json, write_json


KS = (1, 3, 5)


def top_indices(scores, k):
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def recall_at_k(rows, predictions, k):
    return np.mean([
        len(set(row["tags"]).intersection(ranking[:k])) / len(row["tags"])
        for row, ranking in zip(rows, predictions, strict=True)
    ]).item()


def evaluate(rows, predictions, manifest):
    counts = manifest["train_tag_counts"]
    catalog = set(manifest["labels"])
    truth_counts, prediction_counts, matched_counts = Counter(), Counter(), Counter()
    sums = {k: Counter() for k in KS}
    covered_questions = covered_assignments = 0
    examples = []

    for row, ranking in zip(rows, predictions, strict=True):
        truth = set(row["tags"])
        truth_counts.update(truth)
        coverage = len(truth & catalog)
        covered_assignments += coverage
        covered_questions += coverage > 0
        for k in KS:
            found = len(truth.intersection(ranking[:k]))
            sums[k]["hit_rate"] += found > 0
            sums[k]["precision"] += found / k
            sums[k]["recall"] += found / len(truth)

        guess = set(ranking[:max(KS)])
        prediction_counts.update(guess)
        matched_counts.update(truth & guess)
        if not truth & guess and len(examples) < 20:
            examples.append({
                "id": row["id"],
                "truth": sorted(truth),
                "predictions": ranking[:max(KS)],
            })

    buckets = {
        "unseen_in_train": lambda n: n == 0,
        "train_1_to_9": lambda n: 1 <= n < 10,
        "train_10_to_99": lambda n: 10 <= n < 100,
        "train_100_plus": lambda n: n >= 100,
    }
    frequency_slices = {}
    for name, in_bucket in buckets.items():
        tags = [tag for tag in truth_counts if in_bucket(counts.get(tag, 0))]
        total = sum(truth_counts[tag] for tag in tags)
        covered = sum(truth_counts[tag] for tag in tags if tag in catalog)
        frequency_slices[name] = {
            "test_tags": len(tags),
            "test_assignments": total,
            "catalog_coverage": covered / total if total else None,
            "recall_at_5": sum(matched_counts[tag] for tag in tags) / total if total else None,
        }

    universe = truth_counts.keys() | prediction_counts.keys()
    micro_denominator = truth_counts.total() + prediction_counts.total()
    return {
        "questions": len(rows),
        "test_tags": len(truth_counts),
        "catalog_question_coverage": covered_questions / len(rows),
        "catalog_assignment_coverage": covered_assignments / truth_counts.total(),
        "top_k": {str(k): {key: value / len(rows) for key, value in scores.items()}
                  for k, scores in sums.items()},
        "micro_f1_at_5": 2 * matched_counts.total() / micro_denominator,
        "macro_f1_at_5": float(np.mean([
            2 * matched_counts[tag] / (truth_counts[tag] + prediction_counts[tag])
            for tag in sorted(universe)
        ])),
        "frequency_slices": frequency_slices,
        "most_missed_tags": (truth_counts - matched_counts).most_common(20),
        "most_overpredicted_tags": (prediction_counts - matched_counts).most_common(20),
        "zero_hit_examples": examples,
    }


def save_evaluation(out, model, manifest, rows, predictions, elapsed, settings):
    report = evaluate(rows, predictions, manifest)
    identity = json.dumps(manifest, sort_keys=True).encode("utf-8")
    report.update({
        "model": model,
        "benchmark_id": hashlib.sha256(identity).hexdigest(),
        "catalog_size": len(manifest["labels"]),
        "batch_inference_ms_per_question": round(elapsed * 1000 / len(rows), 4) if elapsed is not None else None,
        "settings": settings,
    })
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, ranking in zip(rows, predictions, strict=True):
            stream.write(json.dumps({"id": row["id"], "tags": row["tags"], "ranking": ranking}) + "\n")
    write_json(out / "metrics.json", report)
    print(f"{model}: test Recall@5={report['top_k']['5']['recall']:.4f}, "
          f"HitRate@5={report['top_k']['5']['hit_rate']:.4f}")


def compare(args):
    left = read_json(args.baseline / "metrics.json")
    right = read_json(args.candidate / "metrics.json")
    if left["benchmark_id"] != right["benchmark_id"]:
        raise ValueError("Runs must use the same prepared dataset and tag catalog.")

    differences = []
    with (args.baseline / "predictions.jsonl").open(encoding="utf-8") as baseline, \
            (args.candidate / "predictions.jsonl").open(encoding="utf-8") as candidate:
        for baseline_line, candidate_line in zip(baseline, candidate, strict=True):
            a, b = json.loads(baseline_line), json.loads(candidate_line)
            if (a["id"], a["tags"]) != (b["id"], b["tags"]):
                raise ValueError("Test questions and true tags differ between runs.")
            truth = set(a["tags"])
            delta = len(truth.intersection(b["ranking"][:5])) - len(truth.intersection(a["ranking"][:5]))
            differences.append(delta / len(truth))

    deltas = np.asarray(differences)
    rng = np.random.default_rng(args.seed)
    bootstrap = [deltas[rng.integers(len(deltas), size=len(deltas))].mean()
                 for _ in range(args.resamples)]
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    summary = {
        "baseline": left["model"],
        "candidate": right["model"],
        "test_questions": len(deltas),
        "baseline_recall_at_5": left["top_k"]["5"]["recall"],
        "candidate_recall_at_5": right["top_k"]["5"]["recall"],
        "recall_at_5_delta": deltas.mean().item(),
        "paired_bootstrap_95_ci": [float(lower), float(upper)],
        "bootstrap_resamples": args.resamples,
        "bootstrap_seed": args.seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, summary)
    print(json.dumps(summary, indent=2))
