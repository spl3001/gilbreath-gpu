// GPU sieve kernels. One window = K periods of M = 30030 integers, starting at lo = M*K0.
//  A classSieve : for each residue class r coprime to M, sieve n = lo + M*k + r by primes 17..T in shared memory
//  B transpose  : class bitmaps -> ordinary mod-30 bitmap (1 = survivor), 1001 bytes per period
//  C semiprimes : survivors below T^3 that are composite are p*q with T < p <= q; clear them using a table of primes q
// compiled by build_kernels.py (NVRTC)
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
#define M 30030u
#define LOGK 18
#define K (1u << LOGK)
#define KW (K / 32)
#define NCLS 5760
#define THREADS 256

extern "C" {
// small primes: p, inv = M^-1 mod p, c = -K0 mod p
__global__ void prepare(const u32* p, u32* c, u32 n, u64 K0) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { u32 m = (u32)(K0 % p[i]); c[i] = m ? p[i] - m : 0; }
}
static __device__ __forceinline__ u32 startOf(u32 p, u32 inv, u32 c, u32 r, float rf) {
    // (c - r*inv) mod p ; p < 2^24, r < 2^15, so the float quotient is off by at most one
    u32 q = (u32)(rf * ((float)inv / (float)p));
    int x = (int)(r * inv - q * p);
    if (x < 0) x += p; else if (x >= (int)p) x -= p;
    int s = (int)c - x;
    return s < 0 ? s + p : s;
}
static __device__ __forceinline__ u32 startFast(u32 p, u32 inv, float f, u32 c, u32 r, float rf) {
    u32 q = (u32)(rf * f);
    int x = (int)(r * inv - q * p);
    if (x < 0) x += p; else if (x >= (int)p) x -= p;
    int s = (int)c - x;
    return s < 0 ? s + p : s;
}
// n1: primes below 1024 (all threads share each prime); then one prime per thread
__global__ void classSieve(const u32* P, const u32* INV, const float* FI, const u32* C, u32 n1, u32 n2, u32 n, const u16* cls, u32* out) {
    __shared__ u32 s[KW];
    const u32 t = threadIdx.x, r = cls[blockIdx.x]; const float rf = (float)r;
    for (u32 i = t; i < KW; i += THREADS) s[i] = 0;
    __syncthreads();
    for (u32 i = 0; i < n1; i++) {
        u32 p = P[i], st = p * THREADS;
        for (u32 k = startOf(p, INV[i], C[i], r, rf) + t * p; k < K; k += st) atomicOr(&s[k >> 5], 1u << (k & 31));
    }
    for (u32 i = n1 + t; i < n2; i += THREADS) {
        u32 p = P[i];
        for (u32 k = startFast(p, INV[i], FI[i], C[i], r, rf); k < K; k += p) atomicOr(&s[k >> 5], 1u << (k & 31));
    }
    for (u32 i = n2 + t; i < n; i += THREADS) { // p > K: at most one hit
        u32 k = startFast(P[i], INV[i], FI[i], C[i], r, rf);
        if (k < K) atomicOr(&s[k >> 5], 1u << (k & 31));
    }
    __syncthreads();
    u32* o = out + (size_t)blockIdx.x * KW;
    for (u32 i = t; i < KW; i += THREADS) o[i] = s[i];
}
// map[b*8+j] = class index of 30b+RES[j], or 0xFFFF when divisible by 7, 11 or 13
__global__ void transpose(const u32* in, const u16* map, u32* out) {
    __shared__ u32 w[NCLS];
    const u32 kw = blockIdx.x;
    for (u32 i = threadIdx.x; i < NCLS; i += THREADS) w[i] = in[(size_t)i * KW + kw];
    __syncthreads();
    u32* o = out + (size_t)kw * 8008;
    for (u32 i = threadIdx.x; i < 8008; i += THREADS) {
        u32 v = 0;
        for (u32 j = 0; j < 4; j++) {
            u32 pos = i * 4 + j, k = pos / 1001, b = pos - k * 1001;
            for (u32 e = 0; e < 8; e++) { u32 c = map[b * 8 + e]; if (c != 0xFFFF) v |= ((~w[c] >> k) & 1) << (j * 8 + e); }
        }
        o[i] = v;
    }
}
__constant__ u8 RES[8] = {1, 7, 11, 13, 17, 19, 23, 29};
__constant__ u8 RIX[30] = {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 3, 0, 0, 0, 4, 0, 5, 0, 0, 0, 6, 0, 0, 0, 0, 0, 7};
// One sub-window [lo, lo+W); keeping it within the L2 cache makes the scattered atomics much cheaper on big-cache GPUs.
__global__ void semiprimes(const u32* P, u32 n, const u8* Q, u64 qBytes, u64 lo, u64 W, u32* out, u32* err) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 p = P[i];
    u64 q0 = (lo + p - 1) / p, b = q0 / 30, n0 = b * 30 * p - lo; // n0 may wrap below lo; compared unsigned
    u32 len = (u32)((W / p + 60) / 30) + 1;
    if (b + len >= qBytes) { *err = 1; return; }
    for (u32 j = 0; j < len && (n0 < W || j == 0 || (long long)n0 < 0); j++, n0 += 30 * p)
        for (u32 m = Q[b + j]; m; m &= m - 1) {
            u64 x = n0 + RES[__ffs(m) - 1] * p;
            if (x < W) { u32 y = (u32)(x / 30), e = (u32)(x - (u64)y * 30); atomicAnd(&out[y >> 2], ~(1u << ((y & 3) * 8 + RIX[e]))); }
        }
}

// ---- difference triangles ----
// Region = 8192 bitmap bytes of own columns, preceded by 1024 bytes of history. Columns are half-gaps in bytes,
// index = end column, e[j] <- |e[j]-e[j-1]|. Own columns start at H. Row r is valid for columns > r.
// Same block argument as gilbreath.cpp: H >= 520 is enforced, so own columns stay binary through row 512 once a
// row is all binary; the host re-examines any region whose left neighbour settled later than that.
#define TILE 9
#define NT 256
#define HB 0x80808080u
#define F_WIDE 0x8000
#define F_BAD 0x4000
#define F_DEEP 0x2000
static __device__ __forceinline__ u32 absFull(u32 a, u32 b) { // bytes, full range
    u32 t = (a | HB) - (b & ~HB), ge = ((a & ~b) | (~(a ^ b) & t)) & HB, d = t ^ (~(a ^ b) & HB);
    u32 l = (ge ^ HB) >> 7, m = (l << 8) - l;
    return (d ^ m) + l;
}
static __device__ __forceinline__ u32 absSmall(u32 a, u32 b) { // all bytes <= 127
    u32 t = (a | HB) - b, m = ~t & HB, l = m >> 7;
    return ((t & ~HB) ^ (m - l)) + l;
}
static __device__ __forceinline__ u32 join(u32 a, u32 b) { // later part wins the "last prime" field
    return ((a & ~0x3FFFFu) + (b & ~0x3FFFFu)) | ((b & 0x3FFFFu) ? (b & 0x3FFFFu) : (a & 0x3FFFFu));
}
static __device__ __forceinline__ u32 bytesFrom(int c0, int lim) { // mask of bytes whose column c0+i >= lim
    int k = lim - c0; return k <= 0 ? ~0u : k >= 4 ? 0u : ~0u << (8 * k);
}
__global__ void triangles(const u32* bits, u32 ov, u32 nreg, u32 perBlock, u16* settle, u32* hist) {
    __shared__ union { u8 c[NT * TILE * 4]; u32 w[NT * TILE]; } S;
    __shared__ u32 sc[2][NT], edge[2][NT + 1], fl[3], hs[256], hcount, bad;
    const u32 t = threadIdx.x;
    hs[t] = 0;
    for (u32 reg = blockIdx.x * perBlock; reg < (blockIdx.x + 1) * perBlock && reg < nreg; reg++) {
        const u32* in = bits + (ov + reg * 8192 - 1024) / 4;
        u32 w[TILE], me = 0, hc = 0;
        for (u32 k = 0; k < TILE; k++) {
            u32 wi = t * TILE + k, x = w[k] = in[wi]; S.w[wi] = 0;
            if (x) { u32 b = 31 - __clz(x); me = join(me, ((u32)__popc(x) << 18) | (60 * wi + 15 * (b >> 3) + (RES[b & 7] + 1) / 2)); }
            if (wi < 256) hc += __popc(x);
        }
        if (t == 0) { hcount = 0; bad = 0; fl[0] = fl[1] = fl[2] = 0; edge[0][0] = edge[1][0] = 0; }
        sc[0][t] = me;
        __syncthreads();
        if (hc) atomicAdd(&hcount, hc);
        u32 cur = 0;
        for (u32 d = 1; d < NT; d <<= 1) { // inclusive scan
            sc[cur ^ 1][t] = t >= d ? join(sc[cur][t - d], sc[cur][t]) : sc[cur][t];
            cur ^= 1;
            __syncthreads();
        }
        const u32 N = sc[cur][NT - 1] >> 18, H = hcount, pre = t ? sc[cur][t - 1] : 0;
        u32 idx = pre >> 18, prev = pre & 0x3FFFF, myBad = 0;
        if (N > NT * TILE * 4 || H < 520) {
            __syncthreads();
            if (t == 0) settle[reg] = F_BAD;
            continue;
        }
        for (u32 k = 0; k < TILE; k++) for (u32 x = w[k]; x; x &= x - 1) {
            u32 b = __ffs(x) - 1, pos = 60 * (t * TILE + k) + 15 * (b >> 3) + (RES[b & 7] + 1) / 2, g = pos - prev; // pos = (offset+1)/2, fits 18 bits
            if (!prev) g = 0;
            if (g > 254) { g = 255; myBad = 1; }
            S.c[idx] = (u8)g;
            if (idx >= H) atomicAdd(&hs[g], 1);
            idx++; prev = pos;
        }
        if (myBad) atomicOr(&bad, 1);
        __syncthreads();
        if (bad) { __syncthreads(); if (t == 0) settle[reg] = F_WIDE; __syncthreads(); continue; }
        u32 a[TILE + 1], own[TILE], his[TILE];
        const int c0 = t * TILE * 4;
        for (u32 k = 0; k < TILE; k++) {
            a[k + 1] = S.w[t * TILE + k];
            u32 ge = bytesFrom(c0 + 4 * k, H);
            own[k] = ge & ~bytesFrom(c0 + 4 * k, N) & 0xFEFEFEFEu; his[k] = ~ge & 0xFEFEFEFEu;
        }
        edge[0][t + 1] = a[TILE];
        __syncthreads();
        u32 r = 0, last = 0, small = 0, it = 0, res = F_DEEP;
        while (r + 8 < H) {
            a[0] = edge[it & 1][t];
            if (small) {
                for (int q = 0; q < 4; q++) { for (int k = TILE; k > 0; k--) a[k] = absSmall(a[k], (a[k] << 8) | (a[k - 1] >> 24)); a[0] = absSmall(a[0], a[0] << 8); }
            } else {
                for (int q = 0; q < 4; q++) { for (int k = TILE; k > 0; k--) a[k] = absFull(a[k], (a[k] << 8) | (a[k - 1] >> 24)); a[0] = absFull(a[0], a[0] << 8); }
            }
            r += 4;
            u32 o = 0, h = 0, all = 0;
            for (int k = 0; k < TILE; k++) { o |= a[k + 1] & own[k]; if (c0 + 4 * k > (int)r) h |= a[k + 1] & his[k]; all |= a[k + 1]; }
            edge[(it + 1) & 1][t + 1] = a[TILE];
            if (t == 0) fl[(it + 1) % 3] = 0;
            u32 f = (o ? 1 : 0) | (h ? 2 : 0) | (all & HB ? 4 : 0);
            if (f) atomicOr(&fl[it % 3], f);
            __syncthreads();
            f = fl[it % 3]; it++;
            if (f & 1) last = r;
            small = !(f & 4);
            if (!(f & 3)) { res = last + 4; break; }
        }
        if (t == 0) settle[reg] = (u16)res;
        __syncthreads();
    }
    __syncthreads();
    if (hs[t]) atomicAdd(&hist[t], hs[t]);
}
// copy selected regions (with lead bytes in front) into a compact buffer
__global__ void gather(const u32* bits, u32 ov, const u32* list, u32 n, u32 leadBytes, u32* out) {
    u32 len = (2 * 8192 + leadBytes) / 4; // region and its right neighbour
    if (blockIdx.x >= n) return;
    const u32* in = bits + (ov + list[blockIdx.x] * 8192 - leadBytes) / 4;
    for (u32 i = threadIdx.x; i < len; i += blockDim.x) out[(size_t)blockIdx.x * len + i] = in[i];
}
}
