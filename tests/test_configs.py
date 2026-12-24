"""Validate the training CLI's actual config inheritance without importing torch."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from quinine import QuinineArgumentParser

from src.schema import schema


class TrainingConfigTests(unittest.TestCase):
    def test_standard_model_and_task_inheritance(self):
        conf_dir = Path(__file__).resolve().parents[1] / "src" / "conf"
        tasks = {
            "linear_regression": {},
            "sparse_linear_regression": {"sparsity": 3},
            "relu_2nn_regression": {"hidden_layer_size": 100},
        }
        for task, kwargs in tasks.items():
            argv = ["train.py", "--config", str(conf_dir / (task + ".yaml"))]
            with self.subTest(task=task), patch.object(sys, "argv", argv):
                args = QuinineArgumentParser(schema=schema).parse_quinfig()
                self.assertEqual(dict(args.model), {
                    "family": "gpt2", "n_embd": 256, "n_layer": 12, "n_head": 8,
                    "n_positions": 101, "n_dims": 20,
                })
                self.assertEqual(args.training.task, task)
                self.assertEqual(dict(args.training.task_kwargs), kwargs)
                self.assertEqual(args.training.batch_size, 64)
                self.assertEqual(args.training.learning_rate, 0.0001)
                self.assertEqual(args.training.train_steps, 500001)
                self.assertEqual(args.out_dir, "models/" + task)
