# Understanding Generalization and Forgetting in In-Context Continual Learning

**Guangyu Li, Meng Ding and Lijie Hu** · ICML 2026

[Paper](https://arxiv.org/abs/2605.28705) · [OpenReview](https://openreview.net/forum?id=68AMoK2YNk) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

What does a frozen model retain as it reads examples from several tasks in one
prompt? We study generalization, interference, negative transfer, and forgetting
using synthetic regression tasks and a two-task evaluation with Qwen2.5.

## Quick start

From the repository root, run the following command with Python 3.9. It uses
only the standard library and requires no GPU, model weights, or data downloads.

```bash
python src/real_world_llm_eval.py --dry_run_prompt --m_values 1
```

Both prompts contain one SST-2 example followed by one AG News example.
The first asks for a news topic. The second returns to sentiment classification.
The preview prints the prompts without scoring them.

## Experiments

| Experiment | What you need | What you get |
| --- | --- | --- |
| [Real-world experiments](docs/reproduction.md#real-world-experiments) | Qwen2.5-1.5B-Instruct, SST-2 and AG News | Baseline and two-task accuracies, differences and parsing failures |
| [Synthetic experiments](docs/reproduction.md#synthetic-experiments) | One linear regression checkpoint | MSE by context length, task similarity, position or task count |
| [Fixed weights](docs/reproduction.md#fixed-weights) | One linear regression checkpoint | Empirical MSE and a per-task theoretical decomposition |
| [Task families](docs/reproduction.md#task-families) | One checkpoint per task family | Raw and normalized MSE plots |

See [environment setup](docs/reproduction.md#environment) and
[training and checkpoints](docs/reproduction.md#training-and-checkpoints)
before running the full experiments. Training uses CUDA. Git excludes
checkpoints and generated results.

## Citation

```bibtex
@inproceedings{li2026understanding,
  title={Understanding Generalization and Forgetting in In-Context Continual Learning},
  author={Guangyu Li and Meng Ding and Lijie Hu},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026},
  url={https://openreview.net/forum?id=68AMoK2YNk}
}
```

## Contact

[Open an issue](https://github.com/liny556/iccl/issues) or email
[flipped@mail.ustc.edu.cn](mailto:flipped@mail.ustc.edu.cn).

[MIT license](LICENSE)
