import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import load_split, write_json
from .evaluation import recall_at_k, save_evaluation, top_indices


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if name == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return torch.device(name)


def tokenize(tokenizer, rows, max_length):
    return tokenizer(
        [row["title"] for row in rows],
        [row["body"] for row in rows],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


@torch.inference_mode()
def predict_scores(model, tokenizer, rows, max_length, device):
    inputs = tokenize(tokenizer, rows, max_length).to(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        scores = model(**inputs).logits
    return scores.float().cpu().numpy()


def rank_questions(model, tokenizer, rows, labels, args, device):
    model.eval()
    rankings = []
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        scores = predict_scores(model, tokenizer, batch, args.max_length, device)
        rankings.extend(labels[top_indices(scores, 5)].tolist())
    return rankings


def train(args, out, manifest):
    started = perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    labels = np.asarray(manifest["labels"])
    label_ids = {tag: index for index, tag in enumerate(labels)}
    train_rows = load_split(args.data, "train")
    val_rows = load_split(args.data, "val")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint,
        revision=args.revision,
        use_safetensors=True,
        num_labels=len(labels),
        id2label={index: str(tag) for index, tag in enumerate(labels)},
        label2id={str(tag): index for tag, index in label_ids.items()},
        problem_type="multi_label_classification",
    ).to(device)
    max_positions = getattr(model.config, "max_position_embeddings", 512)
    if not 8 <= args.max_length <= max_positions:
        raise ValueError(f"--max-length must be between 8 and {max_positions} for this checkpoint.")

    def collate(rows):
        encoded = tokenize(tokenizer, rows, args.max_length)
        targets = torch.zeros((len(rows), len(labels)), dtype=torch.float32)
        for index, row in enumerate(rows):
            targets[index, [label_ids[tag] for tag in row["tags"] if tag in label_ids]] = 1
        return encoded, targets

    loader = DataLoader(
        train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_counts = torch.tensor([manifest["train_tag_counts"][tag] for tag in labels], device=device)
    weights = ((len(train_rows) - train_counts) / train_counts).sqrt().clamp(1, args.max_pos_weight)
    if isinstance(getattr(model, "classifier", None), torch.nn.Linear):
        # Start near the weighted class priors so rare labels avoid an initial flood of false positives.
        with torch.no_grad():
            prior_logits = (weights * train_counts / (len(train_rows) - train_counts)).log()
            model.classifier.bias.copy_(prior_logits)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * 0.06), total_steps)
    print(f"Fine-tuning {model.config.model_type} on {device} for {total_steps:,} steps "
          f"({'bf16' if mixed_precision else 'fp32'})...", flush=True)

    best_recall = -1.0
    history = []
    model_dir = out / "checkpoint"
    tokenizer.save_pretrained(model_dir)
    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative_loss = torch.zeros((), device=device)
        for step, (encoded, targets) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            targets = targets.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                logits = model(**encoded.to(device)).logits
                loss = binary_cross_entropy_with_logits(logits.float(), targets, pos_weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            cumulative_loss += loss.detach()
            if step % 100 == 0:
                print(f"Epoch {epoch}, step {step}/{len(loader)}, "
                      f"mean train loss={cumulative_loss.item() / step:.4f}", flush=True)

        rankings = rank_questions(model, tokenizer, val_rows, labels, args, device)
        recall = recall_at_k(val_rows, rankings, 5)
        train_loss = cumulative_loss.item() / len(loader)
        print(f"Epoch {epoch}: train loss={train_loss:.4f}, validation Recall@5={recall:.4f}", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_recall_at_5": recall})
        if recall > best_recall:
            best_recall = recall
            best_epoch = epoch
            model.save_pretrained(model_dir)

    training_seconds = perf_counter() - started
    del model, optimizer, scheduler, loader, train_rows, val_rows
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    write_json(out / "model.json", {
        "kind": "bert", "labels": labels.tolist(), "max_length": args.max_length,
    })
    rows = load_split(args.data, "test")
    started = perf_counter()
    rankings = rank_questions(model, tokenizer, rows, labels, args, device)
    elapsed = perf_counter() - started
    save_evaluation(out, model.config.model_type, manifest, rows, rankings, elapsed, {
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "device": str(device),
        "precision": "bf16" if mixed_precision else "fp32",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lr": args.lr,
        "max_pos_weight": args.max_pos_weight,
        "best_epoch": best_epoch,
        "history": history,
        "train_seconds": round(training_seconds, 2),
    })
