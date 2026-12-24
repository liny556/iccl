# Reproduction guide

[Paper](https://arxiv.org/abs/2605.28705) · [Repository overview](../README.md)

Run commands from the repository root in a Bash-compatible shell. The
[Qwen2.5 evaluation](#qwen25-evaluation) is independent of synthetic training.
For synthetic experiments, start with [a checkpoint](#training-and-checkpoints)
and choose a [sweep](#synthetic-sweeps), the [theory comparison](#fixed-weights)
or the [task-family comparison](#task-families).

## Paper index

| Paper result | Where to start | Coverage |
| --- | --- | --- |
| [Figure 1](https://arxiv.org/pdf/2605.28705#page=8) | [Context length](#synthetic-sweeps) and [fixed weights](#fixed-weights) | The two sweeps give raw empirical MSE and the fixed-weight theory terms. |
| [Figure 2](https://arxiv.org/pdf/2605.28705#page=8) | [Task similarity](#synthetic-sweeps) | The sweep saves raw MSE by angle. Figures 1 and 2 use normalized values. |
| [Figure 3](https://arxiv.org/pdf/2605.28705#page=9) | [Task order](#synthetic-sweeps) | The CLI reports position-wise MSE only. The paper also compares forgetting across permutations of the same task set. |
| [Figure 4](https://arxiv.org/pdf/2605.28705#page=14) | [Training](#training-and-checkpoints) | Full training logs `overall_loss` to Weights & Biases when enabled. The supplied config covers the standard model. |
| [Figure 5](https://arxiv.org/pdf/2605.28705#page=22) | [Forgetting evaluation](../src/multi_task_eval.py) | The Python function `eval_multi_task_model` accepts `eval_forgetting=True`. The CLI sweeps leave it disabled. |
| [Table 2](https://arxiv.org/pdf/2605.28705#page=9) | [Qwen2.5 evaluation](#qwen25-evaluation) | The output includes both task accuracies and their changes. |
| [Table 3](https://arxiv.org/pdf/2605.28705#page=23) | [Task families](#task-families) | The plotter scales raw MSE across all positions and context lengths within each family. |

The plotting scripts produce diagnostic plots. Some paper panels require
additional comparisons or normalization as indicated above.

## Environment

Create the Python 3.9 Conda environment from [environment.yml](../environment.yml).

```bash
conda env create -f environment.yml
conda activate in-context-continual-learning
```

Alternatively, in an existing environment, install the
[pip dependencies](../requirements.txt).

```bash
python -m pip install -r requirements.txt
```

For synthetic **training**, run this final step after either installation.
The existing training CLI uses Quinine 0.3.0. Its package metadata pins
PyYAML 5.4 and funcy 1.15, which conflict with the project's dependencies.
Both environment files install the parser's dependencies explicitly. Install
just the parser in the same environment and check all three configurations.

```bash
python -m pip install --no-deps quinine==0.3.0
python -m unittest discover -s tests -p 'test_configs.py' -v
```

This keeps the original parser. `pip check` can still report Quinine's
older version pins. Evaluation from a saved checkpoint does not use Quinine.

The dependency files allow multiple package versions. Record the versions you
use alongside your results. Repeating an experiment with the same output
directory replaces its JSON file. Use a separate `--output_dir` for each run
you want to keep.

The prompt preview needs only the Python standard library. The full test
suite also uses the training parser. Neither command downloads a model or trains a network.

```bash
python src/real_world_llm_eval.py --dry_run_prompt --m_values 1
python -m unittest discover -s tests -v
```

## Qwen2.5 evaluation

[real_world_llm_eval.py](../src/real_world_llm_eval.py) evaluates the Table 2
protocol. Task A is SST-2 sentiment classification and task B is AG News topic
classification. The first run needs access to the model and datasets unless
they are already cached.

```bash
python src/real_world_llm_eval.py \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --m_values 1 3 5 19 \
  --num_test_samples 50 \
  --output_dir results/qwen2_5

python src/plot_paper_results.py \
  results/qwen2_5/qwen2_5_sst2_agnews_iccl_results.json
```

For each context length M, the script takes M examples per task from shuffled
training sets using seed 42. It scores the first 50 SST-2 validation items and
the first 50 AG News test items. The default model dtype is `bfloat16` with
automatic device placement.

| Condition | Demonstrations in order | Query |
| --- | --- | --- |
| Task B baseline | AG News | AG News |
| Task B ICCL | SST-2 then AG News | AG News |
| Task A baseline | SST-2 | SST-2 |
| Task A final | SST-2 then AG News | SST-2 |

The JSON stores the model reference, settings and one row per M. Each delta
subtracts the corresponding single-task accuracy from the two-task accuracy.
Check `parse_failures` alongside the accuracies. The plotting command writes
`qwen2_5_sst2_agnews_iccl_results_plot.pdf` beside the JSON.

To use a local model, pass its directory to `--model_name_or_path` or set
the following variable. A nonempty `ICCL_MODEL_PATH` overrides the command-line
argument. Use `--local_files_only` when the model and both datasets are cached.

```bash
export ICCL_MODEL_PATH=/path/to/Qwen2.5-1.5B-Instruct
```

## Training and checkpoints

**Using an existing checkpoint.** [The loader](../src/eval.py) reads
`config.yaml` and `state.pt` from the same directory. The config must contain
the resolved model settings. Training also generates `metrics.json` for its
own evaluation. The sweeps only need the first two files. A checkpoint
created on CUDA can require CUDA to load, even with `--device cpu`.

**Training a checkpoint.** [train.py](../src/train.py) uses CUDA, including
for the short training check. Confirm that PyTorch can access your GPU.

```bash
python -c 'import torch; print(torch.cuda.is_available())'
```

All three task configs inherit [base.yaml](../src/conf/base.yaml). The
[standard model config](../src/conf/models/standard.yaml) was reconstructed
from the [published architecture](https://arxiv.org/pdf/2605.28705#page=22).
It specifies GPT-2 with 12 layers, 8 attention heads and an embedding size of
256. The model weights are trained locally. Set your Weights & Biases entity
in [wandb.yaml](../src/conf/wandb.yaml) for online logging, or run
`export WANDB_MODE=disabled` to disable logging.

The short check uses the final curriculum dimensions and context length
for 100 steps. It skips logging and does not save a checkpoint.

```bash
python src/train.py --config src/conf/linear_regression.yaml --test_run true
```

For full training, choose the command for each task family you need.
The base config specifies 500,001 training steps per run.

```bash
python src/train.py --config src/conf/linear_regression.yaml
python src/train.py --config src/conf/sparse_linear_regression.yaml
python src/train.py --config src/conf/relu_2nn_regression.yaml
```

New runs write to `models/<task>/<run-id>/` using a generated UUID. At the
end of a full run the script prints the directory and an evaluation command.
If you set `training.resume_id`, the current code restarts at the last saved
step and repeats that step. Use fresh runs when comparing training budgets.

**Set the paths for the commands below.** Replace `pretrained` with the
actual run ID for each locally trained model, or point to an existing
checkpoint directory. Only `LINEAR` is needed for the next two sections.

```bash
LINEAR=models/linear_regression/pretrained
SPARSE=models/sparse_linear_regression/pretrained
RELU=models/relu_2nn_regression/pretrained
```

## Synthetic sweeps

[multi_task_experiments.py](../src/multi_task_experiments.py) uses the
[prompt construction and evaluation code](../src/multi_task_eval.py).
For a context-length sweep and its MSE plot, run both commands below.

```bash
python src/multi_task_experiments.py \
  --model_path "$LINEAR" \
  --experiment context-length \
  --output_dir results \
  --num_eval_batches 100 \
  --batch_size 32

python src/plot_paper_results.py results/context_length_sweep.json
```

Change `--experiment` to select another row. The JSON files below go under
`--output_dir`. Older numeric aliases still work and emit a warning.

| Experiment | Old alias | Output | Interpretation |
| --- | --- | --- | --- |
| `context-length` | `6.2` | `context_length_sweep.json` | Varies M with five tasks |
| `task-similarity` | `6.3` | `task_similarity_sweep.json` | Varies the angle parameter with a shared base weight |
| `task-order` | `6.4` | `task_order_analysis.json` | Reports MSE by task position |
| `num-tasks` | `6.5` | `number_of_tasks_sweep.json` | Varies task count T with M set to T |
| `training-sample-size` | `6.1` | `training_sample_size_sweep.json` | Reuses a single checkpoint for every N |
| `fixed-weight-context-length` | `6.2fw` | `fixed_weight_context_length_sweep.json` | Runs the [theory comparison](#fixed-weights) separately |

`--experiment all` runs the first five rows. The sample-size routine only
labels repeated evaluations of the same checkpoint with different N values.
Measuring the effect of training sample size requires separately trained
checkpoints for each N.

[plot_paper_results.py](../src/plot_paper_results.py) saves
`<input_stem>_plot.pdf` next to the input JSON. For example, after running
`task-similarity` you can specify a destination explicitly.

```bash
python src/plot_paper_results.py \
  results/task_similarity_sweep.json \
  --output results/task_similarity_sweep_plot.pdf
```

## Fixed weights

Run the fixed-weight sweep separately from `all`. The seed controls the
task weights shared across batches and context lengths. The evaluation
still samples fresh inputs.

```bash
python src/multi_task_experiments.py \
  --model_path "$LINEAR" \
  --experiment fixed-weight-context-length \
  --output_dir results \
  --fixed_w_seed 42
```

In `results/fixed_weight_context_length_sweep.json`, each M has empirical
MSEs for the trained Transformer and a `theorem_4_3` block for
[the linear-attention calculation](../src/theorem_4_3.py). Match
`task_0_mse` to `theorem_4_3.task_1.total` because the theory uses one-based
task indices. The generic plotting command shows empirical MSE only.

Check `meta.pretraining_N` before interpreting the theory. The code checks
`training.num_examples`, `training.n_examples` and `training.total_examples`
in the checkpoint config, then falls back to 100,000. It does not read
`training.num_training_examples` for this calculation.

## Task families

[task_family_experiments.py](../src/task_family_experiments.py) expects one
`task_name:model_path` pair per checkpoint. The following command uses all
three directories from [training and checkpoints](#training-and-checkpoints).

```bash
python src/task_family_experiments.py \
  --task_model_pairs "linear_regression:$LINEAR" \
                     "sparse_linear_regression:$SPARSE" \
                     "relu_2nn_regression:$RELU" \
  --n_context_values 1 2 3 5 7 9 11 13 15 19 \
  --output_dir results

python src/plot_task_family_context_sweep.py \
  --json_path results/task_family_context_sweep.json \
  --output_dir results
```

The [task-family plotter](../src/plot_task_family_context_sweep.py) writes
`task_family_<name>_per_task_mse_vs_M.pdf` for normalized MSE and
`task_family_<name>_per_task_mse_vs_M_raw.pdf` for raw MSE.
