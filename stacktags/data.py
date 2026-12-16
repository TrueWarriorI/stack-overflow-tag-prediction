import hashlib
import json
import re
from collections import Counter, defaultdict
from html.parser import HTMLParser
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


SPLITS = ("train", "val", "test")
CHUNK_SIZE = 25_000
BLOCKS = {"blockquote", "br", "div", "hr", "li", "p", "pre", "table", "tr"}


class QuestionHTML(HTMLParser):
    """Keep the text and code in StackSample's HTML bodies."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in BLOCKS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in BLOCKS:
            self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def normalize(text):
    return " ".join(text.split())


def clean_body(html):
    parser = QuestionHTML()
    parser.feed(html)
    parser.close()
    return normalize("".join(parser.parts))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(directory, split):
    with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def tag_statistics(train, min_count, max_tags):
    counts = Counter(tag for row in train for tag in row["tags"])
    ranked = sorted(counts, key=lambda tag: (-counts[tag], tag))
    labels = [tag for tag in ranked if min_count <= counts[tag] < len(train)]
    if max_tags:
        labels = labels[:max_tags]
    if len(labels) < 2:
        raise ValueError("Fewer than two trainable tags. Increase the sample or lower --min-tag-count.")

    pair_counts = Counter(
        pair for row in train for pair in combinations(row["tags"], 2)
    )
    relations = []
    for (left, right), count in pair_counts.items():
        if count < 10:
            continue
        lift = count * len(train) / (counts[left] * counts[right])
        for narrower, broader in ((left, right), (right, left)):
            confidence = count / counts[narrower]
            if confidence >= 0.6 and counts[narrower] < counts[broader] and lift > 1:
                relations.append({
                    "tag": narrower,
                    "associated_tag": broader,
                    "support": count,
                    "confidence": confidence,
                    "lift": lift,
                })
    relations.sort(key=lambda item: (-item["support"], item["tag"], item["associated_tag"]))
    return labels, {tag: counts[tag] for tag in ranked}, relations[:100]


def prepare(args):
    if args.out.exists():
        raise ValueError(f"{args.out} already exists. Choose a new --out directory.")
    if args.max_questions in (1, 2):
        raise ValueError("--max-questions must be 0 (all) or at least 3.")
    for name in ("Questions.csv", "Tags.csv"):
        if not (args.raw / name).is_file():
            raise ValueError(f"Missing {args.raw / name}. Run python download.py.")
    questions = args.raw / "Questions.csv"
    csv_options = {"encoding": args.encoding, "encoding_errors": "replace", "keep_default_na": False}
    print("Reading question dates and IDs...", flush=True)
    metadata = pd.read_csv(questions, usecols=["Id", "CreationDate"], **csv_options)
    metadata["CreationDate"] = pd.to_datetime(
        metadata["CreationDate"], utc=True, errors="coerce", format="ISO8601"
    )
    metadata = metadata.dropna(subset=["CreationDate"]).drop_duplicates("Id")
    if args.max_questions and args.max_questions < len(metadata):
        metadata = metadata.sample(args.max_questions, random_state=args.seed)
    metadata = metadata.sort_values(["CreationDate", "Id"])
    ids = set(metadata["Id"])

    print(f"Joining tags and cleaning {len(ids):,} sampled questions...", flush=True)
    tags_by_id = defaultdict(set)
    tag_chunks = pd.read_csv(
        args.raw / "Tags.csv", usecols=["Id", "Tag"], chunksize=CHUNK_SIZE, **csv_options
    )
    for chunk in tag_chunks:
        for question_id, raw_tag in chunk.loc[chunk["Id"].isin(ids), ["Id", "Tag"]].itertuples(index=False):
            tag = raw_tag.strip()
            if tag:
                tags_by_id[question_id].add(tag)

    text_by_id = {}
    question_chunks = pd.read_csv(
        questions, usecols=["Id", "Title", "Body"], chunksize=CHUNK_SIZE, **csv_options
    )
    for chunk in question_chunks:
        selected = chunk.loc[chunk["Id"].isin(tags_by_id), ["Id", "Title", "Body"]]
        for question_id, title, body in selected.itertuples(index=False):
            text_by_id.setdefault(question_id, (normalize(title), clean_body(body)))

    rows = []
    seen = set()
    for question_id, date in metadata[["Id", "CreationDate"]].itertuples(index=False):
        if question_id not in text_by_id:
            continue
        title, body = text_by_id.pop(question_id)
        if not title and not body:
            continue
        digest = hashlib.sha256(f"{title.casefold()}\0{body.casefold()}".encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({
            "id": question_id,
            "date": date.isoformat(),
            "title": title,
            "body": body,
            "tags": sorted(tags_by_id.pop(question_id)),
        })

    train_end, val_end = int(0.8 * len(rows)), int(0.9 * len(rows))
    splits = (rows[:train_end], rows[train_end:val_end], rows[val_end:])
    if not all(splits):
        raise ValueError("Need nonempty train, validation and test splits after cleaning.")
    labels, counts, relations = tag_statistics(splits[0], args.min_tag_count, args.max_tags)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        manifest = {
            "seed": args.seed,
            "encoding": args.encoding,
            "sampled_questions": len(ids),
            "min_tag_count": args.min_tag_count,
            "max_tags": args.max_tags,
            "labels": labels,
            "train_tag_counts": counts,
            "splits": {},
        }
        for name, split in zip(SPLITS, splits):
            fingerprint = hashlib.sha256()
            with (staging / f"{name}.jsonl").open("wb") as stream:
                for row in split:
                    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                    stream.write(line)
                    fingerprint.update(line)
            manifest["splits"][name] = {
                "count": len(split),
                "start": split[0]["date"],
                "end": split[-1]["date"],
                "sha256": fingerprint.hexdigest(),
            }
        write_json(staging / "manifest.json", manifest)
        write_json(staging / "tag_associations.json", relations)
        staging.rename(args.out)
    print(f"Prepared {len(rows):,} questions, {len(counts):,} observed train tags, "
          f"{len(labels):,} model tags in {args.out}")
