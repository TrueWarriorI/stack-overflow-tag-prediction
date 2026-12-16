import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import clean_body, load_split, normalize, prepare, read_json, write_json
from .evaluation import compare, save_evaluation, top_indices


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def positive(value):
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def train(args):
    if args.out.exists():
        raise ValueError(f"{args.out} already exists. Choose a new --out directory.")
    manifest = read_json(args.data / "manifest.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        if args.model == "prior":
            labels = manifest["labels"]
            rows = load_split(args.data, "test")
            rankings = [labels[:5]] * len(rows)
            write_json(staging / "model.json", {"kind": "prior", "labels": labels})
            save_evaluation(staging, "popular-tags", manifest, rows, rankings, None, {})
        elif args.model == "linear":
            from .linear import train as train_linear

            train_linear(args, staging, manifest)
        else:
            from .bert import train as train_bert

            train_bert(args, staging, manifest)
        staging.rename(args.out)
    print(f"Saved artifacts to {args.out}")


def predict(args):
    import joblib

    metadata = read_json(args.run / "model.json")
    body = args.body_file.read_text(encoding="utf-8-sig") if args.body_file else args.body
    title = normalize(args.title)
    body = clean_body(body) if args.html else normalize(body)
    if not title and not body:
        raise ValueError("Provide a title or a question body.")
    labels = metadata["labels"]
    row = {"title": title, "body": body}
    if metadata["kind"] == "prior":
        print(json.dumps({"tags": labels[:args.top_k]}, ensure_ascii=False))
        return
    if metadata["kind"] == "linear":
        from .linear import predict_scores

        model = joblib.load(args.run / "linear.joblib")
        scores = predict_scores(model, [row])
        score_name = "margin"
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .bert import choose_device, predict_scores

        device = choose_device(args.device)
        checkpoint = args.run / "checkpoint"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
        scores = predict_scores(model, tokenizer, [row], metadata["max_length"], device)
        score_name = "logit"
    indices = top_indices(scores, args.top_k)[0]
    print(json.dumps({"tags": [
        {"tag": labels[index], score_name: float(scores[0, index])} for index in indices
    ]}, ensure_ascii=False, indent=2))


def add_run_options(command, batch_size):
    command.add_argument("--data", type=Path, default=Path("data/prepared"))
    command.add_argument("--out", type=Path, required=True)
    if batch_size:
        command.add_argument("--batch-size", type=positive, default=batch_size)
        command.add_argument("--seed", type=nonnegative, default=42)
    command.set_defaults(handler=train)


def main():
    parser = argparse.ArgumentParser(description="Train, compare and use Stack Overflow tag predictors.")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Join StackSample CSVs and create chronological splits")
    prep.add_argument("--raw", type=Path, default=Path("data/raw"))
    prep.add_argument("--out", type=Path, default=Path("data/prepared"))
    prep.add_argument("--max-questions", type=nonnegative, default=50_000, help="0 uses all questions")
    prep.add_argument("--min-tag-count", type=positive, default=5)
    prep.add_argument("--max-tags", type=nonnegative, default=0, help="0 keeps all eligible tags")
    prep.add_argument("--seed", type=nonnegative, default=42)
    prep.add_argument("--encoding", default="utf-8", help="CSV encoding; malformed bytes are replaced")
    prep.set_defaults(handler=prepare)

    training = commands.add_parser("train", help="Fit a model and evaluate it on the test split")
    models = training.add_subparsers(dest="model", required=True)
    prior = models.add_parser("prior", help="Rank tags by train-set popularity")
    add_run_options(prior, batch_size=None)
    linear = models.add_parser("linear", help="TF-IDF and one-vs-rest LinearSVC")
    add_run_options(linear, batch_size=128)
    linear.add_argument("--text-fields", choices=["title", "title-body"], default="title-body")
    linear.add_argument("--max-features", type=positive, default=25_000)
    linear.add_argument("--jobs", type=positive, default=2)
    linear.add_argument("--c", type=float, default=1.0)
    bert = models.add_parser("bert", help="Fine-tune a transformer with multi-label BCE")
    add_run_options(bert, batch_size=16)
    bert.add_argument("--checkpoint", default="distilbert/distilbert-base-uncased")
    bert.add_argument("--revision", help="Hugging Face model revision or commit")
    bert.add_argument("--epochs", type=positive, default=3)
    bert.add_argument("--max-length", type=positive, default=192)
    bert.add_argument("--lr", type=float, default=3e-5)
    bert.add_argument("--max-pos-weight", type=positive, default=20)
    bert.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    comparison = commands.add_parser("compare", help="Compute a paired test recall difference and interval")
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--candidate", type=Path, required=True)
    comparison.add_argument("--out", type=Path, required=True)
    comparison.add_argument("--seed", type=nonnegative, default=42)
    comparison.add_argument("--resamples", type=positive, default=2000)
    comparison.set_defaults(handler=compare)

    inference = commands.add_parser("predict", help="Suggest tags for a question")
    inference.add_argument("--run", type=Path, required=True)
    inference.add_argument("--title", default="")
    body = inference.add_mutually_exclusive_group()
    body.add_argument("--body", default="")
    body.add_argument("--body-file", type=Path)
    inference.add_argument("--html", action="store_true", help="Interpret the question body as HTML")
    inference.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    inference.add_argument("--top-k", type=positive, default=5)
    inference.set_defaults(handler=predict)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
