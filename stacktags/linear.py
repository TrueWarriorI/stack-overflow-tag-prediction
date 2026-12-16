from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .data import load_split, write_json
from .evaluation import save_evaluation, top_indices


TOKEN_PATTERN = r"(?u)(?:\.[a-z][\w-]*|\b[\w][\w.-]*(?:\+\+|\#)?)(?<![.-])"
MAX_ITERATIONS = 20_000


def question_text(row, text_fields):
    if text_fields == "title":
        return row["title"]
    return f"{row['title']}\n{row['body']}"


def predict_scores(bundle, rows):
    texts = (question_text(row, bundle["text_fields"]) for row in rows)
    features = bundle["vectorizer"].transform(texts)
    return features @ bundle["weights"] + bundle["intercepts"]


def inference_bundle(vectorizer, classifier, text_fields):
    return {
        "vectorizer": vectorizer,
        "weights": np.column_stack([estimator.coef_.ravel() for estimator in classifier.estimators_]),
        "intercepts": np.array([estimator.intercept_[0] for estimator in classifier.estimators_]),
        "text_fields": text_fields,
    }


def train(args, out, manifest):
    labels = np.asarray(manifest["labels"])
    write_json(out / "model.json", {"kind": "linear", "labels": labels.tolist()})
    train_rows = load_split(args.data, "train")
    vectorizer = TfidfVectorizer(
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    started = perf_counter()
    features = vectorizer.fit_transform(question_text(row, args.text_fields) for row in train_rows)
    catalog = set(labels)
    binarizer = MultiLabelBinarizer(classes=labels, sparse_output=True)
    targets = binarizer.fit_transform(catalog.intersection(row["tags"]) for row in train_rows)
    classifier = OneVsRestClassifier(
        LinearSVC(
            C=args.c, class_weight="balanced", dual=True,
            max_iter=MAX_ITERATIONS, random_state=args.seed,
        ),
        n_jobs=args.jobs,
    )
    print(f"Fitting {len(labels):,} classifiers on {features.shape[0]:,} questions "
          f"and {features.shape[1]:,} TF-IDF features...", flush=True)
    with joblib.parallel_backend("threading"), threadpool_limits(limits=1):
        classifier.fit(features, targets)
    training_seconds = perf_counter() - started
    bundle = inference_bundle(vectorizer, classifier, args.text_fields)
    at_limit = int(sum(model.n_iter_ >= MAX_ITERATIONS for model in classifier.estimators_))
    del classifier
    joblib.dump(bundle, out / "linear.joblib", compress=3)
    del train_rows, features, targets

    rows = load_split(args.data, "test")
    rankings = []
    started = perf_counter()
    for offset in range(0, len(rows), args.batch_size):
        scores = predict_scores(bundle, rows[offset:offset + args.batch_size])
        rankings.extend(labels[top_indices(scores, 5)].tolist())
    elapsed = perf_counter() - started
    model_name = "tfidf-linearsvc-title-only" if args.text_fields == "title" else "tfidf-linearsvc"
    save_evaluation(out, model_name, manifest, rows, rankings, elapsed, {
        "text_fields": args.text_fields,
        "features": len(vectorizer.vocabulary_),
        "c": args.c,
        "dual": True,
        "max_iterations": MAX_ITERATIONS,
        "labels_at_iteration_limit": at_limit,
        "device": "cpu",
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_seconds": round(training_seconds, 2),
    })
