// Derived from Genoryn Krypton (krypton-pow/kernels/kryptohash.cu); see NOTICE.
// KryptoHash v1 CUDA kernels. Compiled to PTX (kernels/kryptohash.ptx) with:
//   nvcc -ptx -arch=compute_75 -O3 --use_fast_math -o kernels/kryptohash.ptx kernels/kryptohash.cu
// The PTX is JIT-compiled by the driver for the installed GPU (Turing .. Blackwell).

typedef unsigned int uint;
typedef unsigned long long ulong;
#define KH_FN __device__ __forceinline__
#define KH_G
#define KH_UNROLL _Pragma("unroll 2")
// One 128-byte dataset pair as eight read-only 16-byte loads.
#define KH_LOAD_PAIR(ds, p, d)                                              \
    {                                                                      \
        const uint4* q = (const uint4*)(ds + (ulong)(p) * 32);             \
        _Pragma("unroll") for (int v = 0; v < 8; v++) {                    \
            uint4 x = __ldg(q + v);                                        \
            d[4 * v] = x.x; d[4 * v + 1] = x.y; d[4 * v + 2] = x.z; d[4 * v + 3] = x.w; \
        }                                                                  \
    }
#include "kh_core.h"

extern "C" __global__ void kh_dataset(const uint* __restrict__ cache, uint n, uint* __restrict__ dataset,
                                      uint start, uint count) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    uint i = start + gid;
    uint out[16];
    kh_item(cache, n, i, out);
    uint4* dst = (uint4*)(dataset + (ulong)i * 16);
    dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
    dst[2] = make_uint4(out[8], out[9], out[10], out[11]);
    dst[3] = make_uint4(out[12], out[13], out[14], out[15]);
}

// kh_search cooperatif (Crypto Connection, 06/12/2026, pour Pascal / P104) : meme resultat que kh_hash (kh_core.h), mais les
// 64 acces de chaque hash sont faits par 8 threads ensemble (facon ethminer) : chaque thread lit 16 octets de la paire de
// 128 octets, les 8 lectures d'un acces sont donc contigues (coalescees). Un thread = un nonce, comme l'original ; les
// 8 threads d'un groupe traitent tour a tour les 8 hashes du groupe. Chaque solution est revérifiee au CPU par le mineur.
#define KH_FULL 0xffffffffu
KH_FN uint kh_sel4(uint k, uint a, uint b, uint c, uint d) { return k == 0 ? a : (k == 1 ? b : (k == 2 ? c : d)); }

extern "C" __global__ void __launch_bounds__(256) kh_search(const uint* __restrict__ dataset, uint pairs,
                                     const uint* __restrict__ header, const uint* __restrict__ target,
                                     ulong start_nonce, uint* results, uint max_results) {
    const ulong nonce = start_nonce + (ulong)(blockIdx.x * blockDim.x + threadIdx.x);
    const uint lane = threadIdx.x & 7u;
    uint s[16];
    {
        uint blk[16];
        for (int w = 0; w < 8; w++) blk[w] = header[w];
        blk[8] = (uint)nonce;
        blk[9] = (uint)(nonce >> 32);
        for (int w = 10; w < 16; w++) blk[w] = 0;
        kh_b64(blk, 40u, s);
    }
    uint cf[8];
    const uint q = lane & 3u;
    const uint tw = (lane >= 4u) ? KH_TWEAK : 0u;
#pragma unroll 1
    for (uint h = 0; h < 8u; h++) {
        uint sh[16];
#pragma unroll
        for (int w = 0; w < 16; w++) sh[w] = __shfl_sync(KH_FULL, s[w], h, 8);
        const uint s0h = sh[0];
        uint m0 = kh_sel4(q, sh[0], sh[4], sh[8], sh[12]) ^ tw;
        uint m1 = kh_sel4(q, sh[1], sh[5], sh[9], sh[13]) ^ tw;
        uint m2 = kh_sel4(q, sh[2], sh[6], sh[10], sh[14]) ^ tw;
        uint m3 = kh_sel4(q, sh[3], sh[7], sh[11], sh[15]) ^ tw;
#pragma unroll 4
        for (uint a = 0; a < KH_ACCESSES; a++) {
            const uint idx = a & 31u;
            const uint mine = kh_sel4(idx & 3u, m0, m1, m2, m3);
            const uint x = __shfl_sync(KH_FULL, mine, idx >> 2, 8);
            const uint p = kh_fnv(a ^ s0h, x) % pairs;
            const uint4 d = __ldg((const uint4*)(dataset + (ulong)p * 32) + lane);
            const uint rot = (a & 15u) + 1u;
            m0 = kh_rotl(kh_fnv(m0, d.x), rot);
            m1 = kh_rotl(kh_fnv(m1, d.y), rot);
            m2 = kh_rotl(kh_fnv(m2, d.z), rot);
            m3 = kh_rotl(kh_fnv(m3, d.w), rot);
        }
        const uint ck = kh_fnv(kh_fnv(kh_fnv(m0, m1), m2), m3);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint v = __shfl_sync(KH_FULL, ck, k, 8);
            if (lane == h) cf[k] = v;
        }
    }
    uint c[16];
    for (int k = 0; k < 8; k++) c[k] = cf[k];
    for (int k = 8; k < 16; k++) c[k] = 0;
    uint cv[8], o[16], hh[8];
    kh_iv(cv);
    kh_compress(cv, s, 64u, 1u, o);
    for (int w = 0; w < 8; w++) cv[w] = o[w];
    kh_compress(cv, c, 32u, 10u, o);
    for (int w = 0; w < 8; w++) hh[w] = o[w];
    uint tgt[8];
    for (int w = 0; w < 8; w++) tgt[w] = target[w];
    if (kh_le_target(hh, tgt)) {
        uint slot = atomicAdd(&results[0], 1u);
        if (slot < max_results) {
            results[1 + 2 * slot] = (uint)nonce;
            results[2 + 2 * slot] = (uint)(nonce >> 32);
        }
    }
}

// Test helper: full hash of `count` consecutive nonces.
extern "C" __global__ void kh_hash_batch(const uint* __restrict__ dataset, uint pairs, const uint* __restrict__ header,
                                         ulong start_nonce, uint count, uint* out) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    uint hdr[8], h[8];
    for (int w = 0; w < 8; w++) hdr[w] = header[w];
    kh_hash(dataset, pairs, hdr, start_nonce + gid, h);
    for (int w = 0; w < 8; w++) out[gid * 8 + w] = h[w];
}
