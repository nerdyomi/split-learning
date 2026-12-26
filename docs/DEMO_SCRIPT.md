# Live demo script (about 10 minutes)

## The night before: checklist

- [ ] Both laptops: `git pull`, then `pip install -r requirements.txt`, then `python -m pytest tests -q` → **all tests pass**
- [ ] Both laptops on the **same network**. A **phone hotspot** is safest, because university Wi-Fi often blocks laptop-to-laptop traffic.
- [ ] Server laptop (A): open the firewall once (Administrator PowerShell):
      `powershell -ExecutionPolicy Bypass -File scripts\open_firewall.ps1`
- [ ] Note laptop A's IP (the server prints it at start-up, or run `ipconfig`). Call it `<IP>` below.
- [ ] Laptop B: `python -m sl.check --host <IP>` → `OK`, an RTT, and a throughput figure.
- [ ] Do one full rehearsal of Act 2 on the two laptops.
- [ ] Fallback: if the network fails on the day, run everything on laptop A (`scripts/demo_local.py`). It is the same code over the loopback interface.

Use a terminal font large enough to read from the back of the room. Put the dashboard in a full-screen browser.

---

## Act 1: it is correct (1 min)

Laptop A:

```
python -m pytest tests -q -s -k equivalence
```

**Say:** "Before showing the system, here is the proof that it is correct. With one client, split
learning over TCP and normal training in one place give the *same weights*, bit for bit: the maximum
difference is 0.0. That holds for all three split variants, every cut, and both datasets. It holds
because the server sends back exactly ∂L/∂a, and the chain rule does the rest."

## Act 2: real distributed training across two laptops (4 min)

**Laptop A** (server + client 1):

```
python -m sl.server --mode vanilla --dataset mnist --cut conv2 --clients 2 --rounds 6 --curious
```

Open `http://localhost:8000` and show the empty dashboard waiting for clients.

```
python -m sl.client --host 127.0.0.1 --id 1 --throttle 0.03      # second terminal on A
```

**Laptop B** (client 2):

```
python -m sl.client --host <IP> --id 2 --throttle 0.03
```

**Point at, in order:**

1. **Topology:** two clients from two different machines (different addresses and hostnames). They train
   *one at a time*: the animated arrow shows whose turn it is.
2. **Model split:** the client holds conv1 and conv2 (2.3% of the parameters, 83% of the compute), and the
   server holds fc1 and fc2. "Smashed data: 1,568 floats per image, vs 784 raw pixels."
3. **Loss chart:** coloured per client. The loss keeps falling across turns because the client weights are
   relayed from one client to the next.
4. **Traffic panel:** *measured* bytes on the wire. Almost all of it is activations and gradients, the labels
   are tiny, and the weights relay is small because the client part is small.
5. **Weight updates:** ‖ΔW‖/‖W‖ for each block per round. Both client and server blocks are learning.
6. **Clients table:** each client's label mix, batches, bytes sent and received, and local accuracy.
7. **What the server receives:** heat-maps of the activations. This is all the server ever sees.

## Act 3: fault tolerance (1 min)

While training runs, press **Ctrl+C in client 2's window** on laptop B.

- The dashboard marks client 2 **disconnected**, the event log shows "DROPPED", and training continues with client 1.
- Restart it: `python -m sl.client --host <IP> --id 2 --throttle 0.03`. It **rejoins** and trains from the next round.

**Say:** "Clients in the real world are unreliable. The server times out silent clients, drops them, keeps
training, and lets them rejoin. A crashed server resumes from its checkpoint with `--resume`."

## Act 4: privacy, the honest part (2–3 min)

Scroll to **"Curious server"** (still the same run, `--curious`).

**Say:** "Split learning hides raw data *structurally*. That doesn't mean it's private. Here the server
acts honest-but-curious: it follows the protocol, but it takes the activations it legitimately received
and the client weights it relays, and optimises an image until the client network maps it to the same
activations. The top row is the client's private images, revealed *only for this demo*. The bottom row is
what the server reconstructs."

Then optionally restart with an early cut to show the trade-off (or show `results/figures/e2_*.png`):

```
python -m sl.server --mode vanilla --cut conv1 --clients 2 --rounds 3 --curious --noise 0.3
```

Show the slides with `e2_cut_tradeoff.png`, `e5_defence_tradeoff.png` and the label-leakage table (E6):
"In U-shaped mode the server never receives labels, but it recovers most of them from the gradients."

## Act 5: variants (1 min, optional)

```
python scripts/demo_local.py --clients 3 --mode splitfed      # parallel clients + FedAvg
python scripts/demo_local.py --clients 2 --mode ushaped       # labels stay on the client
python -m sl.server --dataset nslkdd --clients 3 ...          # intrusion detection use case
```

---

## If something goes wrong

| symptom | fix |
|---|---|
| `sl.check` fails / client "connection refused" | wrong IP; server not running; firewall (run `open_firewall.ps1`); switch to a phone hotspot |
| `OSError: address already in use` | an old server is still running: close it, or use `--port 5001 --dash-port 8001` (and `--port 5001` on clients) |
| "client id must be 1..N" | start the server with `--clients N` matching how many clients you use |
| dashboard blank | open `http://localhost:8000` on the **server** laptop (or `http://<IP>:8000` from B) |
| training too fast to watch | raise the client `--throttle` (0.05–0.1) |
| training too slow over Wi-Fi | use `--compress` (half the traffic), `--cut fc1` (128 floats), or fewer `--max-train` samples |
