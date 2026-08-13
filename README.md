# zolli-demo

One job: income classification on the UCI adult census, trained so that it
survives the machine underneath it being destroyed.

Submit it from the Zolli console with this repo and the branch `main`, or:

```
POST /v1alpha1/jobs/from-repo  {"repo": "Zolli-Labs/zolli-demo", "ref": "main"}
```

## What it demonstrates

Not accuracy. **Recovery.** The run writes one checkpoint per epoch; if the
machine it is training on disappears, another machine picks the task up and
continues from the last checkpoint instead of starting over. The line to watch
for in the task's stdout is:

```
RESUMED at epoch 150/300 — that much work survived the machine dying.
```

That line is not aspirational. Rehearsed locally before this repo was pushed:
a first attempt ran 150 epochs and was stopped, a retry was given a
`resume.json`, and it reported `resumed_from_epoch: 150` with
`epochs_executed: 150` — it *inherited* the first 150 epochs rather than
recomputing them. The second number is the one that matters; a run that
restarts from zero can still print a cheerful "resumed".

## Sizing, measured

| | |
|---|---|
| 150 epochs | 15.5 s on an M-series laptop |
| 900 epochs (the default) | ~90 s — long enough to interrupt |
| checkpoint | ~600 KB, one every 50 epochs → 18 per run |

## How the pieces fit

| Thing | Where | Why it is that exact path |
|---|---|---|
| Your code | `/work/inputs/code/` | staged by the host before the run |
| The dataset | `/work/data/census/adult.csv` | `datasets:` names it `census`; the file keeps its name at the origin |
| Checkpoints | `/work/out/ckpt/step-<N>.json` | the relay globs `step-*.json`. `/work/out/checkpoints/` is the plausible spelling and is **not** read |
| Resume marker | `/work/inputs/resume.json` | present only on a retry. Its absence means first attempt |
| Result | `/work/out/metrics.json` | sha256-validated at commit time; a task that does not write it cannot commit |

## Two constraints that shape the code

**The task has no network.** `--network none` is enforced. It cannot
`pip install`, cannot reach Hugging Face, cannot call `load_dataset()`. The
`datasets:` block is how data arrives: the host fetches it before the sandbox
closes, so by the time `train.py` runs the file is already there.

**One repo is one job.** `flashml.yaml` at the root *is* the job definition.
There is no way to put two jobs in one repo at one commit — different jobs are
different branches.

## Why the encoding is deterministic

A resumed attempt runs on a **different machine** and re-derives the feature
space from scratch. If the one-hot encoding or the train/test split differed
between attempts, the restored coefficients would be applied to a different
feature space and would mean nothing — the run would look like it resumed
while silently producing garbage. The encoder is fitted on the full table and
the split uses a fixed seed, so both attempts agree.

## Data

[`scikit-learn/adult-census-income`](https://huggingface.co/datasets/scikit-learn/adult-census-income)
— 32,561 rows, 14 features, predicting whether income exceeds $50K. Missing
values are the literal string `?`, which is why the loader passes
`na_values=["?"]`.
