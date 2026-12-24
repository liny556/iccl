"""Offline checks for the SST-2 and AG News prompts, parsers and summary metrics."""

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import real_world_llm_eval as evaluation


class RealWorldTests(unittest.TestCase):
    def test_offline_preview_preserves_prompt_order(self):
        # Isolate the CLI from all site packages, including torch and datasets.
        preview = subprocess.run(
            [
                sys.executable, "-I", "-S", str(Path(evaluation.__file__)),
                "--dry_run_prompt", "--m_values", "1",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        task_headers = [
            line.split(":")[0] for line in preview.stdout.splitlines()
            if line.startswith("--- Task")
        ]
        self.assertEqual(task_headers, [
            "--- Task 1", "--- Task 2", "--- Task 2",
            "--- Task 1", "--- Task 2", "--- Task 1",
        ])
        self.assertEqual(preview.stdout.splitlines().count("Label:"), 2)

    def test_prediction_labels_and_unknown_responses(self):
        for labels, parse in (
            (evaluation.SST2_LABELS, evaluation.parse_sst2_prediction),
            (evaluation.AG_NEWS_LABELS, evaluation.parse_ag_news_prediction),
        ):
            for index, label in labels.items():
                with self.subTest(label=label):
                    self.assertEqual(parse(f"  {label.upper()}. "), index)
            self.assertEqual(parse("No answer"), -1)

    @patch.object(evaluation, "load_tokenizer_and_model", return_value=(None, None, "mock"))
    @patch.object(evaluation, "load_datasets_and_samples", return_value=([], [], [], []))
    @patch.object(evaluation, "evaluate_accuracy")
    def test_accuracy_deltas_use_the_correct_baseline(self, evaluate, _data, _model):
        # Supply artificial scores to check the summary independently of the model.
        evaluate.side_effect = [
            {"accuracy": accuracy, "parse_failures": failures}
            for failures, accuracy in enumerate([0.25, 0.75, 1.0, 0.75])
        ]
        with patch.object(sys, "argv", ["eval", "--m_values", "1"]):
            args = evaluation.parse_args()
        with redirect_stdout(io.StringIO()):
            payload = evaluation.run_evaluation(args)

        (row,) = payload["rows"]
        self.assertEqual(row["M"], 1)
        self.assertEqual(row["task_b_delta"], 0.5)
        self.assertEqual(row["task_a_delta"], -0.25)
        self.assertEqual(row["parse_failures"], {
            "task_b_baseline": 0,
            "task_b_iccl": 1,
            "task_a_baseline": 2,
            "task_a_final": 3,
        })
