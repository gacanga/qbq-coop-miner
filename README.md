# QBQ coop miner — self-tuning CUDA miner for QUBIQOIN (KryptoHash)

By **Crypto Connection** (crypto-connection.net). Windows and Linux, NVIDIA (Pascal GTX 10xx / P104 up to RTX 50), 0% fee, solo on your own node.

## Download — cc3 (06/12/2026)

| System | File | SHA-256 |
|---|---|---|
| Windows x64 | [QBQ-coop-miner-1.0.0-cc3-windows.zip](QBQ-coop-miner-1.0.0-cc3-windows.zip) | `d3bb6b8a175998dae6d0343d22786e5d060fe19d6cabdab226891359b57a9397` |
| Linux x86_64 (glibc 2.34+, Ubuntu 22.04+, recent HiveOS) | [QBQ-coop-miner-1.0.0-cc3-linux-x86_64.tar.gz](QBQ-coop-miner-1.0.0-cc3-linux-x86_64.tar.gz) | `c459b6a8b7b97ffa19ba3eda282fdd235ace5549ad51985980b59c2a2353aa33` |

Each package: the miner, a start script (`LANCER.bat` / `lancer.sh`), a README (FR/EN), the kernel source, the source patch and the original licenses.
The Linux build is CUDA only (no OpenCL) and loads the NVIDIA driver at run time; it has not been tested on a Linux GPU rig by us yet — reports welcome.

Older versions: [cc2](QBQ-coop-miner-1.0.0-cc2.zip) (fixed 8-thread kernel + blocking sync), [cc1](QBQ-coop-miner-1.0.0-cc1.zip) (official binary with the PTX replaced).

## What it is

Built from the official QUBIQOIN **v1.0.0** sources (github.com/qubiqoin/qubiqoin, tag v1.0.0) with three changes:

1. **Cooperative kernel** ([kh_coop2.cu](kh_coop2.cu)): each KryptoHash does 64 dependent random reads of 128-byte pairs from the 2 GiB
   dataset. The official kernel has one thread read the whole pair; here **L threads cooperate on each hash** and read it in one
   coalesced access (ethminer-style), taking turns on the L hashes of their group. Three variants are built: L = 4, 8, 16.
2. **Self-tuning at start-up**: on each card the miner tries the 3 variants × 3 block sizes (128, 256, 512) for ~2 s on the real
   dataset and keeps the fastest — it adapts to the card it runs on. The choice is printed (`réglage retenu : …`).
   `QBQ_TUNE=off` keeps 8 threads / 256; `QBQ_KERNEL=l4|l8|l16` and `QBQ_BLOCK=128|256|512` force a choice.
3. **Blocking sync**: the CPU sleeps while the GPU computes instead of spinning a full core per card.

Source changes: [cuda-autotune-blocking-sync.patch](cuda-autotune-blocking-sync.patch) (crates/qubiqoin-pow/src/cuda.rs) and the kernel
file above (compiled to PTX `compute_61`, JIT-compiled by the driver for the installed card). Nothing changes in what is sent to the
node: every GPU solution is re-checked on the CPU by the official code before it is submitted.

## Checks

- All 9 variant × block combinations give exactly the same solutions as the official kernel on 262,144 nonces.
- Real mining on our rig: shares accepted, 0 rejected.

## Results (our rig, P104-100, memory +700)

| Miner | MH/s per card | CPU per card |
|---|---|---|
| Official 1.0.0, OpenCL | ~3.7 | |
| Official CUDA (PTX retargeted to sm_61) | ~16 | ~1 core |
| cc1 / cc2 (8 threads) | ~38.3 | 1 core / 0.6% |
| **cc3 (self-tuned)** | **~38.8** | **0.2%** |

## Use

- **Windows**: edit `LANCER.bat` (your `qbq1…` address, card number), run it; one copy per card.
- **Linux**: `./lancer.sh qbq1YOUR_ADDRESS 0` (card 0); one instance per card.

A synced `qubiqoind` must run on the same machine (API `http://127.0.0.1:40334`). Options: `qubiqoin-miner --help`.

## Credits

- **ORCO farm — [OrcoMiner QBQ](https://gitlab.com/orco-miner/orcominer-qbq)**: the blocking-sync change comes from their miner, and they
  published their own 8-threads-per-hash KryptoHash kernel the same day. Thanks to them — have a look at their miner too
  (HiveOS packages, one miner per card).
- QUBIQOIN contributors and Genoryn Krypton contributors for the original code.

## License

Original MIT / Apache-2.0 licenses — see LICENSE-MIT, LICENSE-APACHE, NOTICE. Provided as is, without warranty.
