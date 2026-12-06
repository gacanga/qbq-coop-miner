# QBQ coop miner — QUBIQOIN CUDA miner with a cooperative KryptoHash kernel

By **Crypto Connection** (crypto-connection.net).

## Download (Windows)

[QBQ-coop-miner-1.0.0-cc1.zip](QBQ-coop-miner-1.0.0-cc1.zip) — SHA-256 `4325e3158355c58daf48348b18028866a236ce645d4369b5a08878bb3d70780f`

Inside: `qubiqoin-miner.exe` (modified), `LANCER.bat` (start script), README (FR/EN), the kernel source and the original licenses.

## What it is

The official `qubiqoin-miner.exe` **1.0.0** (github.com/qubiqoin/qubiqoin, SHA-256 `2eb7c57a06316d9701269b0ce3138029de54be0c86426fbac7f8b3040bf25baf`) with **one change**: the embedded CUDA PTX
is replaced with a cooperative `kh_search` kernel ([kh_coop.cu](kh_coop.cu)).

- Each KryptoHash does 64 dependent random reads of 128-byte pairs from the 2 GiB dataset. The official kernel has one thread read
  the whole 128 bytes. Here **8 threads cooperate on each hash**: each reads 16 bytes, so every access is one coalesced 128-byte read
  (ethminer-style); the 8 threads take turns on the 8 hashes of their group (`__shfl_sync`).
- `kh_dataset` and `kh_hash_batch` are unchanged. PTX `compute_61`: runs on Pascal (GTX 10xx, P104) and is JIT-compiled by the driver
  on newer GPUs (we only tested Pascal).
- Modified `qubiqoin-miner.exe` SHA-256: `ebd3697350ff805e2705016daaaa90fb467e226b12e37e4a7a90c49caf84f906`

## Checks

- Same solutions as the official kernel on 262,144 nonces (16,410 / 16,410 and 65 / 65 at a lower target).
- Real mining: 0 rejected. The miner also re-checks every GPU solution on the CPU before submitting it.

## Results (our rig)

| Card | Official OpenCL | Official CUDA (PTX retargeted sm_61) | This kernel |
|---|---|---|---|
| P104-100 (Pascal, mem +700) | ~3.7 MH/s | ~16 MH/s | **~38 MH/s** |

On Pascal the official CUDA build refuses to start (`CUDA_ERROR_INVALID_PTX`, PTX targets sm_75); this build runs there.

## Use

1. Run a synced `qubiqoind` on the same PC (API `http://127.0.0.1:40334` by default).
2. Edit `LANCER.bat`: your `qbq1...` address and the CUDA device number (one instance per card).
3. Start `LANCER.bat`. Options: `qubiqoin-miner.exe --help`.

## License

Original MIT / Apache-2.0 licenses (Genoryn Krypton contributors, QUBIQOIN contributors) — see LICENSE-MIT, LICENSE-APACHE, NOTICE.
Modified kernel provided as is, without warranty.
