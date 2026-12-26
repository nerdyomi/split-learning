"""End-to-end behaviour: multi-client training, fault tolerance, resume, privacy."""
import os
import tempfile
import time
import unittest

from sl.config import SessionConfig
from sl.session import run_local


def small(**kw):
    base = dict(num_clients=2, rounds=2, max_train_per_client=640, max_test_per_client=200)
    base.update(kw)
    return SessionConfig(**base)


class TestSystem(unittest.TestCase):
    def test_all_modes_learn(self):
        for mode in ("vanilla", "ushaped", "splitfed", "fedavg"):
            server, _ = run_local(small(mode=mode, rounds=3))
            self.assertFalse(server.client_errors, mode)
            accs = [h["acc"] for h in server.history]
            self.assertEqual(len(accs), 3)
            self.assertGreater(accs[-1], 0.6, f"{mode} did not learn: {accs}")

    def test_raw_data_and_labels_never_sent_in_ushaped(self):
        server, _ = run_local(small(mode="ushaped"))
        cats = server.history[-1]["bytes"]["by_category"]
        self.assertNotIn("labels", cats)          # labels never leave the client
        self.assertNotIn("debug", cats)

    def test_client_crash_and_rejoin(self):
        # client 2 drops its connection after 3 batches, reconnects, training completes
        server, clients = run_local(small(rounds=3), client_opts={2: {"crash_after": 3}})
        self.assertFalse(server.client_errors)
        self.assertEqual(len(server.history), 3)
        self.assertTrue(all(c.finished for c in clients))
        msgs = " ".join(e["msg"] for e in server.events)
        self.assertIn("DROPPED", msgs)
        rejoins = msgs.count("client 2 joined") + msgs.count("client 2 reconnected")
        self.assertGreaterEqual(rejoins, 2)               # first join + rejoin after crash
        self.assertEqual(server.history[-1]["clients_trained"], 2)   # back in training later

    def test_checkpoint_resume(self):
        from sl.server import SplitServer
        with tempfile.TemporaryDirectory() as d:
            cfg = small(rounds=2)
            run_local(cfg, run_dir=d)
            ck = os.path.join(d, "checkpoint.pt")
            self.assertTrue(os.path.exists(ck))
            cfg2 = small(rounds=3)
            s = SplitServer(cfg2, host="127.0.0.1", port=0, dash_port=None, resume=ck, verbose=False)
            self.assertEqual(s.start_round, 3)
            self.assertEqual(len(s.history), 2)

    def test_curious_server_reconstructs(self):
        server, _ = run_local(small(cut="conv1", rounds=1), curious=True)
        for _ in range(100):                      # inversion runs in a background thread
            if server.privacy:
                break
            time.sleep(0.2)
        p = server.privacy
        self.assertIsNotNone(p)
        self.assertEqual(len(p["recon"]), 6)
        self.assertGreater(sum(p["psnr"]) / 6, 12.0)   # clearly better than noise (~6-8 dB)


if __name__ == "__main__":
    unittest.main(verbosity=2)
