"""验证指标边界和带随机层、动量优化器的 epoch 断点恢复。"""
import copy
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import calculate_metrics
from src.train import run_epoch
from src.utils import atomic_save, capture_rng, restore_rng, run_name, seed_everything


class TrainingContracts(unittest.TestCase):
    def test_topk_macro_f1_and_species_are_distinct(self):
        labels = [0, 1, 2, 2]
        probabilities = np.array([[.8, .1, .1], [.7, .2, .1], [.1, .7, .2], [.1, .1, .8]])
        metrics, predicted, _ = calculate_metrics(labels, probabilities, {0: 0, 1: 0, 2: 1})
        self.assertEqual(predicted.tolist(), [0, 0, 1, 2])
        self.assertEqual(metrics["top1"], 50.0)
        self.assertEqual(metrics["top5"], 100.0)
        self.assertAlmostEqual(metrics["macro_f1"], 4 / 9)
        self.assertEqual(metrics["species_accuracy"], 75.0)
        self.assertEqual(metrics["species_error_count"], 1)

    def test_rank_ablation_has_distinct_run_names(self):
        names = {run_name({"strategy": "lora", "variant": "v4_lora", "seed": 42, "lora_r": rank}) for rank in (4, 8, 16)}
        self.assertEqual(names, {"v4_lora_r4_seed42", "v4_lora_r8_seed42", "v4_lora_r16_seed42"})

    def test_epoch_resume_matches_uninterrupted_with_dropout_and_momentum(self):
        seed_everything(123)
        inputs = torch.randn(19, 5)
        targets = torch.arange(19) % 3
        initial = nn.Sequential(nn.Linear(5, 8), nn.Dropout(.3), nn.Linear(8, 3))
        initial_state = copy.deepcopy(initial.state_dict())
        starting_rng = capture_rng()
        config = {"strategy": "scratch", "epochs": 3, "warmup_epochs": 1, "precision": "fp32",
                  "grad_clip": 0.0, "log_interval": 1000}
        device = torch.device("cpu")

        def fresh():
            model = nn.Sequential(nn.Linear(5, 8), nn.Dropout(.3), nn.Linear(8, 3))
            model.load_state_dict(initial_state)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            loader = DataLoader(TensorDataset(inputs, targets), batch_size=6, shuffle=True,
                                generator=torch.Generator().manual_seed(77))
            return model, optimizer, scaler, loader

        def epoch(items, number):
            model, optimizer, scaler, loader = items
            loader.generator.manual_seed(77 + number)
            return run_epoch(model, loader, nn.CrossEntropyLoss(), device, config, optimizer, scaler,
                             epoch=number, base_lrs=[.1])

        uninterrupted = fresh()
        restore_rng(starting_rng)
        epoch(uninterrupted, 0)
        expected_metrics = epoch(uninterrupted, 1)
        expected_state = copy.deepcopy(uninterrupted[0].state_dict())

        resumed = fresh()
        restore_rng(starting_rng)
        epoch(resumed, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = directory + "/last.pt"
            atomic_save({"model": resumed[0].state_dict(), "optimizer": resumed[1].state_dict(),
                         "scaler": resumed[2].state_dict(), "rng": capture_rng()}, path)
            # 重建对象刻意消耗随机数，随后恢复checkpoint中的随机状态。
            resumed = fresh()
            checkpoint = torch.load(path, weights_only=False)
            resumed[0].load_state_dict(checkpoint["model"])
            resumed[1].load_state_dict(checkpoint["optimizer"])
            resumed[2].load_state_dict(checkpoint["scaler"])
            restore_rng(checkpoint["rng"])
            actual_metrics = epoch(resumed, 1)
        for name, expected in expected_state.items():
            self.assertTrue(torch.equal(resumed[0].state_dict()[name], expected), name)
        self.assertEqual(actual_metrics["loss"], expected_metrics["loss"])
        self.assertEqual(actual_metrics["top1"], expected_metrics["top1"])


if __name__ == "__main__":
    unittest.main()
