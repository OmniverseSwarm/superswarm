"""
Train, evaluate and export the SuperSwarm message-sentiment model.

    uv run python train.py            # data/raw -> artifacts/{sentiment.onnx, vocab.json, metrics.json, test_vectors.json}

Model: TF-IDF over unigrams and bigrams (text.py), then a linear SVM with one-vs-rest squared
hinge loss and L2 regularization (the LinearSVC formulation), trained full-batch with L-BFGS in
PyTorch. Messages are split into sentences, each sentence is scored, and the message score is the
combination of its sentence scores (mean, token-weighted mean, or the most confident sentence; chosen
on validation). A temperature fitted on validation turns scores into probabilities.
"""

import collections
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

import text

RAW = Path("data/raw")
OUT = Path("artifacts")
LABELS = ["negative", "neutral", "positive"]
SEED = 7
MIN_DF = 2
MAX_FEATURES = 60_000
LAMBDAS = [3e-5, 1e-4, 3e-4, 1e-3]
S140_PER_CLASS = [0, 50_000]  # extra Sentiment140 tweets per polarity (it has no neutral class)
AGGREGATES = ["mean", "weighted", "confident"]  # how sentence scores combine into a message score

torch.manual_seed(SEED)
torch.set_num_threads(8)


# --- data --------------------------------------------------------------------------------------


def read_csv(name):
    with open(RAW / name, encoding="latin-1", newline="") as f:
        yield from csv.reader(f)


def kaggle(name):
    rows = read_csv(name)
    header = next(rows)
    t, s = header.index("text"), header.index("sentiment")
    return [(r[t], LABELS.index(r[s])) for r in rows if r[s] in LABELS and r[t].strip()]


def manual():
    polarity = {"0": 0, "2": 1, "4": 2}
    return [(r[5], polarity[r[0]]) for r in read_csv("testdata.manual.2009.06.14.csv")]


def s140_sample(per_class, rng):
    """A balanced sample of Sentiment140's negative (0) and positive (4) tweets."""
    if per_class == 0:
        return []
    pools = {"0": [], "4": []}
    for row in read_csv("training.1600000.processed.noemoticon.csv"):
        if row[0] in pools:
            pools[row[0]].append(row[5])
    return [(t, 0) for t in rng.sample(pools["0"], per_class)] + [
        (t, 2) for t in rng.sample(pools["4"], per_class)
    ]


def stratified_split(rows, fraction, rng):
    by_label = collections.defaultdict(list)
    for row in rows:
        by_label[row[1]].append(row)
    train, held = [], []
    for group in by_label.values():
        rng.shuffle(group)
        cut = int(len(group) * fraction)
        held += group[:cut]
        train += group[cut:]
    return train, held


# --- features ----------------------------------------------------------------------------------


class Vectorizer:
    """Vocabulary and IDF learned from training texts; sublinear TF, L2-normalized rows."""

    def __init__(self, texts):
        df = collections.Counter()
        for t in texts:
            df.update(set(text.features(text.tokens(t))))
        kept = [f for f, n in df.items() if n >= MIN_DF]
        kept.sort(key=lambda f: (-df[f], f))  # most frequent first, ties alphabetical: stable across runs
        self.features = kept[:MAX_FEATURES]
        self.index = {f: i for i, f in enumerate(self.features)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[f])) + 1 for f in self.features], dtype=np.float32)

    def counts(self, chunk):
        c = collections.Counter(i for f in text.features(text.tokens(chunk)) if (i := self.index.get(f)) is not None)
        return c

    def matrix(self, chunks):
        """Sparse CSR tensor of L2-normalized log(1+count)*idf rows."""
        crow, col, val = [0], [], []
        for chunk in chunks:
            c = self.counts(chunk)
            idx = np.fromiter(c.keys(), dtype=np.int64, count=len(c))
            x = np.log1p(np.fromiter(c.values(), dtype=np.float32, count=len(c))) * self.idf[idx]
            x /= max(float(np.sqrt((x * x).sum())), 1e-12)
            col += idx.tolist()
            val += x.tolist()
            crow.append(len(col))
        return torch.sparse_csr_tensor(
            torch.tensor(crow), torch.tensor(col, dtype=torch.int64), torch.tensor(val, dtype=torch.float32),
            size=(len(chunks), len(self.features)),
        )


# --- model -------------------------------------------------------------------------------------


def train_svm(x, y, lam, weights):
    """One-vs-rest squared hinge SVM, sum over classes, class-weighted mean over samples."""
    n, v = x.shape
    w = torch.zeros(v, len(LABELS), requires_grad=True)
    b = torch.zeros(len(LABELS), requires_grad=True)
    targets = -torch.ones(n, len(LABELS))
    targets[torch.arange(n), y] = 1
    sample_weight = weights[y]
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        scores = x @ w + b
        hinge = torch.clamp(1 - targets * scores, min=0) ** 2
        loss = (hinge.sum(1) * sample_weight).sum() / sample_weight.sum() + 0.5 * lam * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def class_weights(y):
    counts = torch.bincount(y, minlength=len(LABELS)).float()
    return counts.sum() / (len(LABELS) * counts)


def aggregate(scores, lengths, how):
    """Combine one message's sentence scores [S,3] (sentence token counts [S]) into one score [3]."""
    if how == "mean":
        return scores.mean(0)
    if how == "weighted":
        weights = np.maximum(lengths, 1).astype(np.float32)
        return (scores * weights[:, None]).sum(0) / weights.sum()
    # "confident": the sentence whose best class leads its runner-up by the most
    top2 = np.sort(scores, axis=1)[:, -2:]
    return scores[int(np.argmax(top2[:, 1] - top2[:, 0]))]


def score_messages(vec, w, b, messages, mode, how="mean"):
    """Raw SVM scores per message: one vector for the whole text, or its sentences combined by `how`."""
    if mode == "whole":
        return (vec.matrix(messages) @ w + b).numpy()
    chunks, owner = [], []
    for i, m in enumerate(messages):
        parts = text.sentences(m) or [m]
        chunks += parts
        owner += [i] * len(parts)
    s = (vec.matrix(chunks) @ w + b).numpy()
    lengths = np.array([len(text.tokens(c)) for c in chunks])
    owner = np.array(owner)
    return np.stack([aggregate(s[owner == i], lengths[owner == i], how) for i in range(len(messages))])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(scores, y):
    """The T minimizing validation NLL of softmax(T * scores)."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(20), 400))
    nll = [-np.log(softmax(t * scores)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


# --- evaluation --------------------------------------------------------------------------------


def evaluate(pred, y):
    k = len(LABELS)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per = {}
    for i, name in enumerate(LABELS):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": int(cm[i].sum())}
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
        "per_class": per,
        "confusion": cm.tolist(),  # rows: true label, columns: predicted, both in LABELS order
    }


def ece(probs, y, bins=10):
    """Expected calibration error of the top-class probability."""
    conf, pred = probs.max(1), probs.argmax(1)
    total = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def report(name, m):
    print(f"\n{name}: accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")
    for label, v in m["per_class"].items():
        print(f"  {label:<9} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  n={v['support']}")
    print("  confusion (rows true, cols predicted: neg neu pos):")
    for label, row in zip(LABELS, m["confusion"]):
        print(f"    {label:<9} {row}")


# --- export ------------------------------------------------------------------------------------


def export_onnx(vec, w, b, temperature, path):
    """counts[N,V] -> scores[N,3], probs[N,3]; the same math as Vectorizer.matrix + the SVM."""
    v = len(vec.features)
    init = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "one"),
        numpy_helper.from_array(vec.idf, "idf"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        numpy_helper.from_array(np.array(1e-12, dtype=np.float32), "eps"),
        numpy_helper.from_array(w.numpy().astype(np.float32), "W"),
        numpy_helper.from_array(b.numpy().astype(np.float32), "b"),
        numpy_helper.from_array(np.array(temperature, dtype=np.float32), "T"),
    ]
    nodes = [
        helper.make_node("Add", ["counts", "one"], ["c1"]),
        helper.make_node("Log", ["c1"], ["tf"]),
        helper.make_node("Mul", ["tf", "idf"], ["x"]),
        helper.make_node("Mul", ["x", "x"], ["x2"]),
        helper.make_node("ReduceSum", ["x2", "axis1"], ["ss"], keepdims=1),
        helper.make_node("Sqrt", ["ss"], ["norm"]),
        helper.make_node("Max", ["norm", "eps"], ["safe"]),
        helper.make_node("Div", ["x", "safe"], ["xn"]),
        helper.make_node("MatMul", ["xn", "W"], ["xw"]),
        helper.make_node("Add", ["xw", "b"], ["scores"]),
        helper.make_node("Mul", ["scores", "T"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probs"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "superswarm_sentiment",
        [helper.make_tensor_value_info("counts", TensorProto.FLOAT, ["N", v])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", len(LABELS)]),
         helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["N", len(LABELS)])],
        init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="superswarm")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def dense_counts(vec, chunks):
    m = np.zeros((len(chunks), len(vec.features)), dtype=np.float32)
    for i, chunk in enumerate(chunks):
        for j, n in vec.counts(chunk).items():
            m[i, j] = n
    return m


def main():
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    full_train = kaggle("train.csv")
    train, val = stratified_split(full_train, 0.1, rng)
    tests = {"kaggle_test": kaggle("test.csv"), "s140_manual": manual()}
    print(f"train {len(train)}  val {len(val)}  " + "  ".join(f"{k} {len(v)}" for k, v in tests.items()))

    # model selection on validation, scored the way the app scores messages: per sentence
    val_texts, val_y = [t for t, _ in val], np.array([l for _, l in val])
    best = None
    for extra in S140_PER_CLASS:
        rows = train + s140_sample(extra, random.Random(SEED))
        vec = Vectorizer([t for t, _ in rows])
        x, y = vec.matrix([t for t, _ in rows]), torch.tensor([l for _, l in rows])
        for lam in LAMBDAS:
            w, b = train_svm(x, y, lam, class_weights(y))
            for how in AGGREGATES:
                m = evaluate(score_messages(vec, w, b, val_texts, "sentences", how).argmax(1), val_y)
                print(f"  s140 +{extra:>6}/class  lambda {lam:<7g} {how:<9} val macro-F1 {m['macro_f1']:.4f}  acc {m['accuracy']:.4f}")
                if best is None or m["macro_f1"] > best["val"]["macro_f1"]:
                    best = {"extra": extra, "lam": lam, "how": how, "val": m, "vec": vec, "w": w, "b": b}
    how = best["how"]
    print(f"selected: s140 +{best['extra']}/class, lambda {best['lam']:g}, aggregate {how}")
    temperature = fit_temperature(score_messages(best["vec"], best["w"], best["b"], val_texts, "sentences", how), val_y)
    print(f"temperature {temperature:.3f}")

    # final model: same settings, retrained on all of train.csv (train + val)
    rows = full_train + s140_sample(best["extra"], random.Random(SEED))
    vec = Vectorizer([t for t, _ in rows])
    y = torch.tensor([l for _, l in rows])
    w, b = train_svm(vec.matrix([t for t, _ in rows]), y, best["lam"], class_weights(y))

    metrics = {
        "model": "linear SVM (one-vs-rest squared hinge, L2), TF-IDF unigrams+bigrams, per-sentence scoring",
        "selected": {"s140_per_class": best["extra"], "lambda": best["lam"], "aggregate": how, "temperature": temperature,
                     "features": len(vec.features), "train_rows": len(rows)},
        "validation": best["val"],
        "test": {},
    }
    for name, data in tests.items():
        texts, labels = [t for t, _ in data], np.array([l for _, l in data])
        metrics["test"][name] = {}
        for mode in ("sentences", "whole"):
            scores = score_messages(vec, w, b, texts, mode, how)
            m = evaluate(scores.argmax(1), labels)
            m["ece"] = ece(softmax(temperature * scores), labels)
            metrics["test"][name][mode] = m
        for other in AGGREGATES:  # for the record only; selection used validation
            m = evaluate(score_messages(vec, w, b, texts, "sentences", other).argmax(1), labels)
            metrics["test"][name][f"aggregate_{other}"] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
        majority = int(np.bincount([l for _, l in full_train]).argmax())
        metrics["test"][name]["majority_baseline"] = evaluate(np.full(len(labels), majority), labels)
        report(f"{name} (per-sentence scoring, {how}, as used by the app)", metrics["test"][name]["sentences"])
        print(f"  whole-text scoring: macro-F1 {metrics['test'][name]['whole']['macro_f1']:.3f}   "
              f"majority baseline macro-F1 {metrics['test'][name]['majority_baseline']['macro_f1']:.3f}   "
              f"ECE {metrics['test'][name]['sentences']['ece']:.3f}")

    export_onnx(vec, w, b, temperature, OUT / "sentiment.onnx")
    (OUT / "vocab.json").write_text(json.dumps(
        {"version": 1, "labels": LABELS, "aggregate": how, "temperature": temperature, "features": vec.features},
        ensure_ascii=False))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # check the ONNX graph against PyTorch, then pin text processing + scores for the Rust port
    import onnxruntime as ort

    session = ort.InferenceSession(str(OUT / "sentiment.onnx"))
    probe = [t for t, _ in tests["kaggle_test"][:200]]
    onnx_scores = session.run(["scores"], {"counts": dense_counts(vec, probe)})[0]
    torch_scores = score_messages(vec, w, b, probe, "whole")
    assert np.allclose(onnx_scores, torch_scores, atol=1e-4), np.abs(onnx_scores - torch_scores).max()
    print(f"\nONNX matches PyTorch (max diff {np.abs(onnx_scores - torch_scores).max():.2e})")

    edge = ["", "   ", "Sooo happy!!! See you @ana_b at http://x.co/abc :)", "I don`t like this. Not at all...\nWhy?",
            "Dr. Chen said no. We'll appeal?! ok", "This is GREAT news — truly ‘wonderful’.", "ünïcödé café!"]
    cases = []
    for message in edge + [t for t, _ in tests["kaggle_test"][:120]] + [t for t, _ in tests["s140_manual"][:60]]:
        parts = text.sentences(message) or [message]
        s = score_messages(vec, w, b, [message], "sentences", how)[0]
        cases.append({
            "text": message,
            "sentences": text.sentences(message),
            "tokens": [text.tokens(p) for p in parts],
            "counts": [sorted([j, n] for j, n in vec.counts(p).items()) for p in parts],
            "scores": s.tolist(),
            "probs": softmax(temperature * s[None])[0].tolist(),
        })
    (OUT / "test_vectors.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1))
    print(f"wrote {len(cases)} test vectors and the model to {OUT}/")


if __name__ == "__main__":
    main()
