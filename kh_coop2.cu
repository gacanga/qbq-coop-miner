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

// kh_search cooperatif, version 2 (Crypto Connection, 06/12/2026) : meme resultat que kh_hash (kh_core.h).
// Les 64 acces de chaque hash sont faits par L fils ensemble (facon ethminer) : chaque fil lit W = 32/L mots (4*W octets)
// de la paire de 128 octets, les L lectures d'un acces sont contigues (coalescees). Un fil = un nonce, comme l'original ;
// les L fils d'un groupe traitent tour a tour les L hashes du groupe. Trois variantes sont compilees (L = 4, 8, 16) et le
// mineur choisit au demarrage la plus rapide sur la carte presente (avec la taille de bloc). kh_search = L 8 (cc1/cc2).
// Chaque solution est reverifiee au CPU par le mineur.
#define KH_FULL 0xffffffffu

template <int L>
__device__ __forceinline__ void kh_search_t(const uint* __restrict__ dataset, uint pairs, const uint* __restrict__ header,
                                            const uint* __restrict__ target, ulong start_nonce, uint* results,
                                            uint max_results) {
    constexpr int W = 32 / L;  // mots du melange par fil
    const ulong nonce = start_nonce + (ulong)(blockIdx.x * blockDim.x + threadIdx.x);
    const uint lane = threadIdx.x & (uint)(L - 1);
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
#pragma unroll 1
    for (uint h = 0; h < (uint)L; h++) {
        uint sh[16];
#pragma unroll
        for (int w = 0; w < 16; w++) sh[w] = __shfl_sync(KH_FULL, s[w], h, L);
        uint m[W];
#pragma unroll
        for (int i = 0; i < W; i++) {
            const uint w = lane * W + i;
            const uint j = w & 15u;
            uint v = sh[0];
#pragma unroll
            for (int k = 1; k < 16; k++) v = (j == (uint)k) ? sh[k] : v;
            m[i] = v ^ ((w >= 16u) ? KH_TWEAK : 0u);
        }
        const uint s0h = sh[0];
#pragma unroll 4
        for (uint a = 0; a < KH_ACCESSES; a++) {
            const uint idx = a & 31u;
            const uint comp = idx & (uint)(W - 1);
            uint mine = m[0];
#pragma unroll
            for (int i = 1; i < W; i++) mine = (comp == (uint)i) ? m[i] : mine;
            const uint x = __shfl_sync(KH_FULL, mine, idx / (uint)W, L);
            const uint p = kh_fnv(a ^ s0h, x) % pairs;
            const uint rot = (a & 15u) + 1u;
            const uint* src = dataset + (ulong)p * 32 + lane * W;
            if constexpr (W >= 4) {
#pragma unroll
                for (int v = 0; v < W / 4; v++) {
                    const uint4 d = __ldg((const uint4*)src + v);
                    m[4 * v + 0] = kh_rotl(kh_fnv(m[4 * v + 0], d.x), rot);
                    m[4 * v + 1] = kh_rotl(kh_fnv(m[4 * v + 1], d.y), rot);
                    m[4 * v + 2] = kh_rotl(kh_fnv(m[4 * v + 2], d.z), rot);
                    m[4 * v + 3] = kh_rotl(kh_fnv(m[4 * v + 3], d.w), rot);
                }
            } else {
                const uint2 d = __ldg((const uint2*)src);
                m[0] = kh_rotl(kh_fnv(m[0], d.x), rot);
                m[1] = kh_rotl(kh_fnv(m[1], d.y), rot);
            }
        }
        if constexpr (W >= 4) {
            constexpr int G = W / 4;  // groupes de 4 mots par fil
            uint ck[G];
#pragma unroll
            for (int g = 0; g < G; g++)
                ck[g] = kh_fnv(kh_fnv(kh_fnv(m[4 * g], m[4 * g + 1]), m[4 * g + 2]), m[4 * g + 3]);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint v = __shfl_sync(KH_FULL, ck[k % G], k / G, L);
                if (lane == h) cf[k] = v;
            }
        } else {
            // W == 2 : le groupe k = mots 4k..4k+3 est porte par les fils 2k (mots 4k, 4k+1) et 2k+1 (4k+2, 4k+3)
            const uint p0 = __shfl_down_sync(KH_FULL, m[0], 1, L);
            const uint p1 = __shfl_down_sync(KH_FULL, m[1], 1, L);
            const uint ck = kh_fnv(kh_fnv(kh_fnv(m[0], m[1]), p0), p1);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint v = __shfl_sync(KH_FULL, ck, 2 * k, L);
                if (lane == h) cf[k] = v;
            }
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

// header: 8 words, target: 8 words (LE 256-bit), results[0] = count, then (lo, hi) nonce pairs.
// Grille : un multiple de 16 fils (blocs de 128, 256 ou 512).
extern "C" __global__ void __launch_bounds__(512) kh_search(const uint* __restrict__ dataset, uint pairs,
        const uint* __restrict__ header, const uint* __restrict__ target, ulong start_nonce, uint* results,
        uint max_results) {
    kh_search_t<8>(dataset, pairs, header, target, start_nonce, results, max_results);
}
extern "C" __global__ void __launch_bounds__(512) kh_search_l4(const uint* __restrict__ dataset, uint pairs,
        const uint* __restrict__ header, const uint* __restrict__ target, ulong start_nonce, uint* results,
        uint max_results) {
    kh_search_t<4>(dataset, pairs, header, target, start_nonce, results, max_results);
}
extern "C" __global__ void __launch_bounds__(512) kh_search_l16(const uint* __restrict__ dataset, uint pairs,
        const uint* __restrict__ header, const uint* __restrict__ target, ulong start_nonce, uint* results,
        uint max_results) {
    kh_search_t<16>(dataset, pairs, header, target, start_nonce, results, max_results);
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
