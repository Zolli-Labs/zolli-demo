"""Income classification on the UCI adult census, trained so it survives death.

The point of this job is not the model. It is that training CONTINUES when the
machine it is running on is destroyed.

Two fixed paths make that work, and both spellings are load-bearing:

  * state is written to /work/out/ckpt/step-<N>.json   (NOT checkpoints/)
  * /work/inputs/resume.json is read on start          (present only on a retry)

Everything else is ordinary scikit-learn. There are no FlashML imports: the
contract is CLI flags in, metrics.json out.

A task has no network. The census CSV is already on disk under the work
directory because the host agent fetched it from Hugging Face before the run
started.

`/work` is a naming convention, not a guaranteed mount. On the container
tiers it really is /work; on the trusted tier (Colab, RunPod pods — hosts
that cannot nest Docker) there is no container, and the agent says where the
work directory actually is through FLASHML_WORK_DIR. A workload that
hardcodes /work writes to the host's root filesystem as root, exits 0, and
fails its attempt with "produced no metrics.json" — which is exactly what
this script did five times on a pod before this paragraph was written.

On sizing: an SGD classifier converges on this table in well under a second,
which leaves no run to interrupt. A small MLP over many epochs is genuinely
more computation rather than padding, and gives a run with a middle. Checkpoint
frequency is separate from epoch count on purpose — the state is a weight
matrix, so writing one every epoch would produce gigabytes of JSON.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The dataset marks missing values with a literal "?" rather than an empty
# field, so pandas will not treat them as NaN unless told to.
MISSING = "?"
TARGET = "income"
POSITIVE = ">50K"
CLASSES = np.array([0, 1])

NUMERIC = [
    "age",
    "fnlwgt",
    "education.num",
    "capital.gain",
    "capital.loss",
    "hours.per.week",
]


def build_features(csv_path: Path, seed: int):
    """Load and encode the census table.

    Deterministic on purpose: a resumed attempt runs this again on a DIFFERENT
    machine and must land on the same feature space, or the restored weights
    would be applied to different columns and mean nothing — the run would look
    like it resumed while silently producing garbage. The encoder is fitted on
    the full table and the split uses a fixed seed, so both attempts agree.
    """
    frame = pd.read_csv(csv_path, na_values=[MISSING], skipinitialspace=True)
    labels = (frame[TARGET].astype(str).str.strip() == POSITIVE).to_numpy(int)
    frame = frame.drop(columns=[TARGET])

    categorical = [c for c in frame.columns if c not in NUMERIC]
    frame[categorical] = frame[categorical].fillna("missing").astype(str)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded = encoder.fit_transform(frame[categorical])
    numeric = StandardScaler().fit_transform(frame[NUMERIC].fillna(0.0))

    features = np.hstack([numeric, encoded]).astype(np.float64)
    return train_test_split(
        features, labels, test_size=0.2, random_state=seed, stratify=labels
    )


def newest_checkpoint(ckpt_dir: Path):
    """The highest-numbered step-<N>.json, or None."""
    found = sorted(
        ckpt_dir.glob("step-*.json"),
        key=lambda p: int(p.stem.split("-")[1]),
    )
    return found[-1] if found else None


def load_resume(resume_path: Path, ckpt_dir: Path):
    """Return (epoch, coefs, intercepts) to continue from, or (0, None, None).

    The presence of resume.json is what says "you are a retry". Its absence is
    a first attempt, and a first attempt starts from nothing — never from a
    stale checkpoint left lying in the output directory.
    """
    if not resume_path.exists():
        return 0, None, None

    latest = newest_checkpoint(ckpt_dir)
    if latest is None:
        # A retry that died before writing its first checkpoint. The honest
        # answer is to start over and say so, rather than imply progress that
        # does not exist.
        return 0, None, None

    state = json.loads(latest.read_text())
    coefs = [np.asarray(a, dtype=np.float64) for a in state["coefs"]]
    intercepts = [np.asarray(a, dtype=np.float64) for a in state["intercepts"]]
    return int(state["epoch"]), coefs, intercepts


def write_checkpoint(ckpt_dir: Path, epoch: int, accuracy: float, model) -> None:
    """One checkpoint. The relay discovers these by globbing step-*.json, so
    the filename shape is part of the contract, not a convention.

    Weights are rounded to six decimals: full float repr roughly doubles the
    file for precision no evaluation here can see.
    """
    payload = {
        "epoch": epoch,
        "accuracy": accuracy,
        "coefs": [np.round(a, 6).tolist() for a in model.coefs_],
        "intercepts": [np.round(a, 6).tolist() for a in model.intercepts_],
    }
    (ckpt_dir / f"step-{epoch}.json").write_text(json.dumps(payload))


def main() -> None:
    # The agent's contract: on no-container tiers this points at the real
    # work directory. Defaulting to /work keeps container tiers byte-identical.
    work = os.environ.get("FLASHML_WORK_DIR", "/work")

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=f"{work}/out")
    parser.add_argument("--data", default=f"{work}/data/census")
    # Overridable so the resume path can be exercised outside the work dir.
    parser.add_argument("--resume", default=f"{work}/inputs/resume.json")
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    # Net size as a flag on EVERY branch, whether or not the branch's yaml
    # passes it. The sweep branch sweeps --hidden; a branch whose script
    # lacks the flag exits 2 from argparse on every machine at once — and
    # the visible error leads with a Docker platform warning that buries
    # the argparse line. Shared arg surface, per-branch yaml.
    parser.add_argument("--hidden", default="256,128")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out = Path(args.out)
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.data) / "adult.csv"
    print(f"reading {csv_path}", flush=True)
    x_train, x_test, y_train, y_test = build_features(csv_path, args.seed)
    print(f"train {x_train.shape}  test {x_test.shape}", flush=True)

    start_epoch, coefs, intercepts = load_resume(Path(args.resume), ckpt_dir)

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    model = MLPClassifier(hidden_layer_sizes=hidden, random_state=args.seed)
    # Prime the estimator so partial_fit continues rather than restarts, and so
    # the weight matrices exist before we overwrite them.
    model.partial_fit(x_train[:2], y_train[:2], classes=CLASSES)

    if coefs is not None:
        model.coefs_ = coefs
        model.intercepts_ = intercepts
        print(
            f"RESUMED at epoch {start_epoch}/{args.epochs} "
            f"— that much work survived the machine dying.",
            flush=True,
        )
    else:
        print("starting from scratch", flush=True)

    began = time.time()
    accuracy = float("nan")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.partial_fit(x_train, y_train, classes=CLASSES)

        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            accuracy = float(accuracy_score(y_test, model.predict(x_test)))
            write_checkpoint(ckpt_dir, epoch, accuracy, model)
            print(
                f"epoch {epoch}/{args.epochs}  accuracy {accuracy:.4f}  checkpoint",
                flush=True,
            )

    predictions = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions)),
        "epochs_executed": args.epochs - start_epoch,
        "resumed_from_epoch": start_epoch,
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "features": int(x_train.shape[1]),
        "hidden_layer_sizes": list(hidden),
        "wall_seconds": round(time.time() - began, 2),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
