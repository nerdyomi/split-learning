"""Wire format: tensors survive the round trip; compression and accounting behave."""
import socket
import unittest

import torch

from sl.protocol import Channel, ProtocolError, average_states, decode, encode, MAGIC


class TestProtocol(unittest.TestCase):
    def roundtrip(self, tensors, compress=False, meta=None):
        frame, acct = encode("ACT", meta or {"step": 3}, tensors, compress)
        hlen = int.from_bytes(frame[4:8], "big")
        header = frame[16:16 + hlen]
        payload = frame[16 + hlen:]
        return decode(header, payload), acct, frame

    def test_exact_float32_and_int64(self):
        a, y = torch.randn(8, 16, 7, 7), torch.randint(0, 10, (8,))
        m, acct, _ = self.roundtrip({"a": a, "y": y})
        self.assertTrue(torch.equal(m.t["a"], a))
        self.assertTrue(torch.equal(m.t["y"], y))
        self.assertEqual(m.meta["step"], 3)
        self.assertEqual(acct["activations"], a.numel() * 4)
        self.assertEqual(acct["labels"], y.numel() * 8)

    def test_compression_halves_bytes(self):
        a = torch.randn(64, 1568)
        m, acct, _ = self.roundtrip({"a": a}, compress=True)
        self.assertEqual(acct["activations"], a.numel() * 2)
        self.assertEqual(m.t["a"].dtype, torch.float32)
        self.assertLess(float((m.t["a"] - a).abs().max()), 1e-2)

    def test_eval_traffic_is_separate(self):
        _, acct, _ = self.roundtrip({"a": torch.zeros(4, 4)}, meta={"phase": "eval"})
        self.assertIn("eval", acct)
        self.assertNotIn("activations", acct)

    def test_over_a_real_socket(self):
        s1, s2 = socket.socketpair()
        a, b = Channel(s1, "client"), Channel(s2, "server")
        x = torch.randn(32, 128)
        n = a.send("ACT", {}, {"a": x})
        m = b.recv("ACT")
        self.assertTrue(torch.equal(m.t["a"], x))
        self.assertEqual(n, m.nbytes)
        self.assertEqual(a.traffic.snapshot()["total"], n)
        a.send("GRAD", {})
        with self.assertRaises(ProtocolError):
            b.recv("ACT")
        a.close(); b.close()

    def test_rejects_garbage(self):
        s1, s2 = socket.socketpair()
        s1.sendall(b"GET / HTTP/1.1\r\n\r\n" + b"x" * 32)
        with self.assertRaises(ProtocolError):
            Channel(s2, "server").recv()
        s1.close(); s2.close()

    def test_fedavg_average(self):
        s = average_states([{"w": torch.ones(3)}, {"w": torch.zeros(3)}], [3, 1])
        self.assertTrue(torch.allclose(s["w"], torch.full((3,), 0.75)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
