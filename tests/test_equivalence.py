"""THE correctness proof: split learning == ordinary training.

With one client, the same initial weights, the same batches in the same
order and the same optimiser, a model trained by split learning over TCP
(forward pass split between client and server code, gradients sent over the
wire) must end with the SAME weights as the full model trained normally in
one place. If the cut, the gradient hand-off or the protocol were wrong,
this would fail.
"""
import unittest

from sl.config import SessionConfig
from sl.verify import max_weight_difference


class TestEquivalence(unittest.TestCase):
    def check(self, mode, dataset="mnist", cut="auto"):
        cfg = SessionConfig(mode=mode, dataset=dataset, cut=cut, num_clients=1, rounds=2,
                            max_train_per_client=640, max_test_per_client=128)
        d = max_weight_difference(cfg)
        print(f"  {mode:9s} {dataset:7s} cut={cfg.cut:6s} max |w_split - w_central| = {d:.2e}")
        self.assertLess(d, 1e-5)

    def test_vanilla_mnist(self):
        self.check("vanilla")

    def test_ushaped_mnist(self):
        self.check("ushaped")

    def test_splitfed_mnist(self):
        self.check("splitfed")

    def test_fedavg_mnist(self):
        self.check("fedavg")

    def test_vanilla_nslkdd(self):
        self.check("vanilla", "nslkdd")

    def test_ushaped_nslkdd(self):
        self.check("ushaped", "nslkdd")

    def test_every_mnist_cut(self):
        for cut in ("conv1", "conv2", "fc1"):
            self.check("vanilla", cut=cut)


if __name__ == "__main__":
    unittest.main(verbosity=2)
