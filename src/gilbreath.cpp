// Gilbreath (Proth-Gilbreath) conjecture verifier.
//
//   a_0 = primes,  a_{k+1}(i) = |a_k(i+1) - a_k(i)|.   Conjecture: a_k(1) = 1 for all k >= 1.
//
// We work on half-gaps e_0(j) = (p_j - p_{j-1})/2 for p_j >= 5, so e_r = a_{r+1}/2 and the
// "settled" alphabet {0,2} becomes {0,1}.  A "column" j is the set of entries whose support
// ENDS at prime p_j.  Entry (r+1,j) depends only on (r,j) and (r,j-1).
//
// Block argument.  Own columns [b0,b1) are evaluated together with D columns of history.
// Let r_b <= D be the first row where every valid entry (history included) is binary.  Own
// columns then stay binary through row D.  Below row D a non-binary value can only enter via
// column b0-1, so it suffices that the previous block has settled by row D.  We therefore
// choose D >= settle(previous block), and retry with a larger D if r_b > D.  At a chunk start
// D = DMAX, so the merge step must check that the global depth is below DMAX - 72 (8120).
//
// Reported depth G = first order k such that all a_k entries (except the left edge) are 0/2.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX512VBMI2__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#define USE_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define USE_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#endif

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// ---------------------------------------------------------------- tuning
static u32 SEG = 512 * 1024;      // sieve segment, bytes (30 integers per byte), power of two
static u32 TILE = 32 * 1024;      // L1 tile for small primes
static const u32 DMAX = 8192;     // deepest history
static const u32 BLK = 16384;     // columns per difference block
static const u64 LEAD = 1u << 20; // integers sieved before a chunk to supply DMAX history primes

// ---------------------------------------------------------------- wheel tables
static const u8 RES[8] = {1, 7, 11, 13, 17, 19, 23, 29};
static int RIDX[30];
static int Q210[48], Q210IDX[210];
struct Wheel { u8 mask, delta, corr, pad; u32 next; };
static Wheel W[512];                 // [rp*48 + qidx]
static u8 C30[8][9], M30[8][8];      // one 30-cycle: byte corrections and masks
static u8 BITPOS[64], SHIFT1[64];

static void initTables() {
    for (int i = 0; i < 30; i++) RIDX[i] = -1;
    for (int i = 0; i < 8; i++) RIDX[RES[i]] = i;
    int n = 0;
    for (int q = 1; q < 210; q++) if (q % 2 && q % 3 && q % 5 && q % 7) { Q210IDX[q] = n; Q210[n++] = q; }
    for (int rp = 0; rp < 8; rp++) {
        for (int i = 0; i < 48; i++) {
            int q = Q210[i], q2 = i == 47 ? 211 : Q210[i + 1];
            int rn = RES[rp] * q % 30, d = q2 - q;
            W[rp * 48 + i] = {(u8)~(1u << RIDX[rn]), (u8)d, (u8)((RES[rp] * d + rn) / 30), 0, (u32)(rp * 48 + (i + 1) % 48)};
        }
        for (int k = 0; k < 8; k++) {
            C30[rp][k] = (u8)(RES[rp] * RES[k] / 30);
            M30[rp][k] = (u8)~(1u << RIDX[RES[rp] * RES[k] % 30]);
        }
    }
    for (int i = 0; i < 64; i++) SHIFT1[i] = (u8)(i ? i - 1 : 0);
    for (int i = 0; i < 64; i++) BITPOS[i] = (u8)(30 * (i / 8) + RES[i % 8]);
}

// ---------------------------------------------------------------- base primes
static std::vector<u32> BASE; // primes > 79 (beyond the pre-sieve)
static u64 isqrt64(u64 n) {
    u64 r = (u64)__builtin_sqrt((double)n);
    while ((unsigned __int128)r * r > n) r--;
    while ((unsigned __int128)(r + 1) * (r + 1) <= n) r++;
    return r;
}
static void makeBase(u64 limit) {
    std::vector<u8> small(65537, 1);
    std::vector<u32> sp;
    for (u32 i = 3; i <= 65536; i += 2) if (small[i]) {
        sp.push_back(i);
        for (u64 j = (u64)i * i; j <= 65536; j += 2 * i) small[j] = 0;
    }
    const u64 S = 1 << 18; // odds per segment
    std::vector<u8> s(S);
    std::vector<u64> nxt(sp.size());
    for (size_t i = 0; i < sp.size(); i++) nxt[i] = ((u64)sp[i] * sp[i] - 1) / 2; // index k <-> 2k+1
    for (u64 lo = 0; 2 * lo + 1 <= limit; lo += S) {
        std::fill(s.begin(), s.end(), 1);
        for (size_t i = 0; i < sp.size() && (u64)sp[i] * sp[i] <= 2 * (lo + S) + 1; i++) {
            u64 j = nxt[i] - lo;
            for (; j < S; j += sp[i]) s[j] = 0;
            nxt[i] = j + lo;
        }
        for (u64 k = 0; k < S; k++) if (s[k]) {
            u64 p = 2 * (lo + k) + 1;
            if (p > limit) return;
            if (p > 79) BASE.push_back((u32)p);
        }
    }
}

// ---------------------------------------------------------------- pre-sieve by 7..79
static const u32 PIECE = 4096;
struct PreBuf { u32 period; std::vector<u8> d; };
static std::vector<PreBuf> PRE;
static void initPre() {
    const std::vector<std::vector<u32>> groups = {{7, 11, 13, 17}, {19, 23, 29}, {31, 37}, {41, 43}, {47, 53}, {59, 61}, {67, 71}, {73, 79}};
    for (auto& g : groups) {
        PreBuf b; b.period = 1;
        for (u32 p : g) b.period *= p;
        b.d.assign(b.period + PIECE + 64, 0);
        for (size_t i = 0; i < b.d.size(); i++)
            for (int k = 0; k < 8; k++) {
                bool ok = true;
                for (u32 p : g) if ((30 * i + RES[k]) % p == 0) ok = false;
                if (ok) b.d[i] |= 1 << k;
            }
        PRE.push_back(std::move(b));
    }
}

// ---------------------------------------------------------------- segmented sieve
// Packed sieving prime: [ p/30 : 28 | wheel : 9 | byte offset : 23 ]
struct Sieve {
    u64 byte0, endByte;            // current segment start, end of everything
    std::unique_ptr<u8[]> raw; u8* s;
    size_t basePos = 0;
    struct Small { u32 p, pos; u8 rp, k; };
    std::vector<Small> small;
    std::vector<u64> medium;
    // buckets
    static const size_t BB = 8192;
    std::vector<u64*> cur; u32 ringMask = 0; u64 segNo = 0;
    std::vector<void*> slabs; u64* freeList = nullptr;
    int segShift;

    Sieve(u64 firstByte, u64 lastByte) : byte0(firstByte), endByte(lastByte) {
        raw.reset(new u8[SEG + 256]);
        s = (u8*)(((uintptr_t)raw.get() + 127) & ~(uintptr_t)63);
        segShift = __builtin_ctz(SEG);
        u64 maxp = BASE.empty() ? 100 : BASE.back();
        u64 need = (maxp / 30 * 10 + 64) / SEG + 3, r = 4;
        while (r < need) r *= 2;
        ringMask = (u32)r - 1;
        cur.assign(r, nullptr);
    }
    ~Sieve() { for (void* p : slabs) ::operator delete(p, std::align_val_t(BB)); }

    u64* newBlock(u64* prev) {
        if (!freeList) {
            const size_t N = 512;
            char* m = (char*)::operator new(N * BB, std::align_val_t(BB));
            slabs.push_back(m);
            for (size_t i = 0; i < N; i++) { u64* b = (u64*)(m + i * BB); b[0] = (u64)(uintptr_t)freeList; freeList = b; }
        }
        u64* b = freeList; freeList = (u64*)(uintptr_t)b[0];
        b[0] = (u64)(uintptr_t)prev;
        return b + 1;
    }
    inline void push(u32 slot, u64 v) {
        u64* c = cur[slot];
        if (__builtin_expect(((uintptr_t)c & (BB - 1)) == 0, 0)) c = newBlock(c); // null or block full
        *c++ = v;
        cur[slot] = c;
    }
    void activate(u64 segEndByte) {
        const u64 lo = byte0 * 30, hiByte = std::min(segEndByte, endByte);
        const u64 largeFrom = (u64)SEG * 15 + 30, smallTo = TILE;
        for (; basePos < BASE.size(); basePos++) {
            u64 p = BASE[basePos];
            if (p * p / 30 >= hiByte) break;
            u64 q = lo / p + (lo % p != 0);
            if (q < p) q = p;
            u8 rp = (u8)RIDX[p % 30];
            if (p < smallTo) {
                while (RIDX[q % 30] < 0) q++;
                small.push_back({(u32)p, (u32)(p * q / 30 - byte0), rp, (u8)RIDX[q % 30]});
            } else {
                u32 m = q % 210;
                while (!(m % 2 && m % 3 && m % 5 && m % 7)) { q++; if (++m == 210) m = 0; }
                unsigned __int128 n = (unsigned __int128)p * q;
                u64 nb = (u64)(n / 30);
                u64 off = nb - byte0, w = rp * 48 + Q210IDX[m];
                if (p < largeFrom) medium.push_back((p / 30) << 32 | w << 23 | off);
                else {
                    if (nb >= endByte) continue; // never hits inside this run
                    push((u32)((segNo + (off >> segShift)) & ringMask), (p / 30) << 32 | w << 23 | (off & (SEG - 1)));
                }
            }
        }
    }
    template <int RP> static inline void crossSmall(u8* t, u32 len, Small& sp) {
        const u32 p = sp.p, d = p / 30; u32 pos = sp.pos; int k = sp.k;
        // finish the partial cycle
        auto step = [&]() {
            t[pos] &= M30[RP][k];
            int k2 = k + 1;
            if (k2 == 8) { pos += d * 2 + (RES[RP] + C30[RP][0] - C30[RP][7]); k = 0; }
            else { pos += d * (RES[k2] - RES[k]) + C30[RP][k2] - C30[RP][k]; k = k2; }
        };
        while (k != 0 && pos < len) step();
        if (k == 0) {
            const u32 o1 = d * 6 + C30[RP][1], o2 = d * 10 + C30[RP][2], o3 = d * 12 + C30[RP][3], o4 = d * 16 + C30[RP][4],
                      o5 = d * 18 + C30[RP][5], o6 = d * 22 + C30[RP][6], o7 = d * 28 + C30[RP][7];
            constexpr int R[8] = {1, 7, 11, 13, 17, 19, 23, 29};
            constexpr auto mk = [](int r) constexpr { int b = 0; constexpr int R2[8] = {1, 7, 11, 13, 17, 19, 23, 29}; for (int i = 0; i < 8; i++) if (R2[i] == r % 30) b = i; return (u8)~(1u << b); };
            constexpr u8 m0 = mk(R[RP] * 1), m1 = mk(R[RP] * 7), m2 = mk(R[RP] * 11), m3 = mk(R[RP] * 13), m4 = mk(R[RP] * 17), m5 = mk(R[RP] * 19), m6 = mk(R[RP] * 23), m7 = mk(R[RP] * 29);
            while (pos + o7 < len) {
                u8* q = t + pos;
                q[0] &= m0; q[o1] &= m1; q[o2] &= m2; q[o3] &= m3; q[o4] &= m4; q[o5] &= m5; q[o6] &= m6; q[o7] &= m7;
                pos += p;
            }
            while (pos < len) step();
        }
        sp.pos = pos - len; sp.k = (u8)k;
    }
    // Sieve the current segment; returns its length in bytes. Data in s[]. Call advance() afterwards.
    u32 segment() {
        u32 len = (u32)std::min<u64>(SEG, endByte - byte0);
        activate(byte0 + SEG);
        for (u32 a = 0; a < SEG; a += PIECE) {
            const u8* b[8];
            for (int i = 0; i < 8; i++) b[i] = PRE[i].d.data() + (byte0 + a) % PRE[i].period;
            u8* o = s + a;
            for (u32 i = 0; i < PIECE; i++) o[i] = b[0][i] & b[1][i] & b[2][i] & b[3][i] & b[4][i] & b[5][i] & b[6][i] & b[7][i];
        }
        if (byte0 == 0) { // restore 7..79, drop 1
            s[0] = s[1] = s[2] = 0;
            for (u32 n = 7; n < 90; n++) {
                bool pr = n % 2 && n % 3 && n % 5 && (n == 7 || n % 7);
                if (pr && RIDX[n % 30] >= 0) s[n / 30] |= 1 << RIDX[n % 30];
            }
        }
        for (u32 a = 0; a < SEG; a += TILE)
            for (auto& sp : small) switch (sp.rp) {
                case 0: crossSmall<0>(s + a, TILE, sp); break;
                case 1: crossSmall<1>(s + a, TILE, sp); break;
                case 2: crossSmall<2>(s + a, TILE, sp); break;
                case 3: crossSmall<3>(s + a, TILE, sp); break;
                case 4: crossSmall<4>(s + a, TILE, sp); break;
                case 5: crossSmall<5>(s + a, TILE, sp); break;
                case 6: crossSmall<6>(s + a, TILE, sp); break;
                case 7: crossSmall<7>(s + a, TILE, sp); break;
            }
        for (u64& e : medium) {
            u32 d = (u32)(e >> 32), w = (u32)(e >> 23) & 511, pos = (u32)e & 0x7FFFFF;
            while (pos < SEG) { const Wheel& x = W[w]; s[pos] &= x.mask; pos += d * x.delta + x.corr; w = x.next; }
            e = (u64)d << 32 | (u64)w << 23 | (pos - SEG);
        }
        u32 slot = (u32)(segNo & ringMask);
        u64* c = cur[slot]; cur[slot] = nullptr;
        while (c) {
            u64* b = (u64*)(((uintptr_t)c - 1) & ~(uintptr_t)(BB - 1));
            for (u64* e = b + 1; e < c; e++) {
                u64 v = *e; u32 d = (u32)(v >> 32), w = (u32)(v >> 23) & 511, pos = (u32)v & 0x7FFFFF;
                const Wheel& x = W[w];
                s[pos] &= x.mask;
                pos += d * x.delta + x.corr;
                push((u32)((segNo + (pos >> segShift)) & ringMask), (u64)d << 32 | (u64)x.next << 23 | (pos & (SEG - 1)));
            }
            c = (u64*)(uintptr_t)b[0];
            b[0] = (u64)(uintptr_t)freeList; freeList = b;
        }
        if (len < SEG) memset(s + len, 0, SEG - len);
        memset(s + SEG, 0, 64);
        return len;
    }
    void advance() { byte0 += SEG; segNo++; }
};

// ---------------------------------------------------------------- statistics
struct Result {
    u64 from = 0, to = 0, primes = 0, firstPrime = 0, lastPrime = 0;
    u32 maxGap = 0; u64 maxGapAt = 0;            // gap and its lower prime
    u32 depth = 0, depthValue = 0; u64 depthAt = 0; // G, witness value a_{G-1}, last prime of its support
    std::vector<u64> gapHist = std::vector<u64>(2048);  // by half-gap
    std::vector<u16> rowMax = std::vector<u16>(DMAX);   // max of e_r
    std::map<u32, u64> blockDepth;                // depth of each 16384-column block
    struct Ev { u32 depth; u64 at; u32 gap; };
    std::vector<Ev> events;
    double secs = 0, secsDiff = 0; size_t redone = 0;
    u32 floor = 0;      // depths below this need no witness (and are not reported)
    u32 tailSettle = 0; // row from which the very last column stays binary (0 = not late); see gpuChunk
};
static u32 EVENT_DEPTH = 800;

// ---------------------------------------------------------------- difference engine
// e[i] = |e[i+1]-e[i]| for i < n; returns the max. Forward in place is safe: loads precede the store.
static inline u32 stepRow(u16* e, u32 n) { // reads run ahead of writes, so this vectorises in place
    u16 m = 0;
    for (u32 i = 0; i < n; i++) { u16 a = e[i], b = e[i + 1], d = (u16)(a > b ? a - b : b - a); e[i] = d; m = m > d ? m : d; }
    return m;
}
template <class T> static u32 rangeMax(const T* e, u32 n) { T m = 0; for (u32 i = 0; i < n; i++) m = m > e[i] ? m : e[i]; return m; }

// Vector of 64 bytes holding T lanes. prevIn(p,c) = lanes of c shifted up by one, filled from the top of p.
template <class T> struct Vec;
#if defined(USE_AVX512)
alignas(64) static u8 IDX8[64]; alignas(64) static u16 IDX16[32];
static const bool idxInit = [] { for (int i = 0; i < 64; i++) IDX8[i] = (u8)(63 + i); for (int i = 0; i < 32; i++) IDX16[i] = (u16)(31 + i); return true; }();
template <> struct Vec<u8> {
    __m512i v;
    static Vec load(const u8* p) { return {_mm512_loadu_si512(p)}; }
    void store(u8* p) const { _mm512_storeu_si512(p, v); }
    static Vec prevIn(Vec p, Vec c) { return {_mm512_permutex2var_epi8(p.v, _mm512_load_si512(IDX8), c.v)}; }
    static Vec absd(Vec a, Vec b) { return {_mm512_sub_epi8(_mm512_max_epu8(a.v, b.v), _mm512_min_epu8(a.v, b.v))}; }
    static Vec max(Vec a, Vec b) { return {_mm512_max_epu8(a.v, b.v)}; }
};
template <> struct Vec<u16> {
    __m512i v;
    static Vec load(const u16* p) { return {_mm512_loadu_si512(p)}; }
    void store(u16* p) const { _mm512_storeu_si512(p, v); }
    static Vec prevIn(Vec p, Vec c) { return {_mm512_permutex2var_epi16(p.v, _mm512_load_si512(IDX16), c.v)}; }
    static Vec absd(Vec a, Vec b) { return {_mm512_sub_epi16(_mm512_max_epu16(a.v, b.v), _mm512_min_epu16(a.v, b.v))}; }
    static Vec max(Vec a, Vec b) { return {_mm512_max_epu16(a.v, b.v)}; }
};
#elif defined(USE_AVX2)
template <> struct Vec<u8> {
    __m256i v;
    static Vec load(const u8* p) { return {_mm256_loadu_si256((const __m256i*)p)}; }
    void store(u8* p) const { _mm256_storeu_si256((__m256i*)p, v); }
    static Vec prevIn(Vec p, Vec c) { return {_mm256_alignr_epi8(c.v, _mm256_permute2x128_si256(p.v, c.v, 0x21), 15)}; }
    static Vec absd(Vec a, Vec b) { return {_mm256_sub_epi8(_mm256_max_epu8(a.v, b.v), _mm256_min_epu8(a.v, b.v))}; }
    static Vec max(Vec a, Vec b) { return {_mm256_max_epu8(a.v, b.v)}; }
};
template <> struct Vec<u16> {
    __m256i v;
    static Vec load(const u16* p) { return {_mm256_loadu_si256((const __m256i*)p)}; }
    void store(u16* p) const { _mm256_storeu_si256((__m256i*)p, v); }
    static Vec prevIn(Vec p, Vec c) { return {_mm256_alignr_epi8(c.v, _mm256_permute2x128_si256(p.v, c.v, 0x21), 14)}; }
    static Vec absd(Vec a, Vec b) { return {_mm256_sub_epi16(_mm256_max_epu16(a.v, b.v), _mm256_min_epu16(a.v, b.v))}; }
    static Vec max(Vec a, Vec b) { return {_mm256_max_epu16(a.v, b.v)}; }
};
#elif defined(USE_NEON)
template <> struct Vec<u8> {
    uint8x16_t v;
    static Vec load(const u8* p) { return {vld1q_u8(p)}; }
    void store(u8* p) const { vst1q_u8(p, v); }
    static Vec prevIn(Vec p, Vec c) { return {vextq_u8(p.v, c.v, 15)}; }
    static Vec absd(Vec a, Vec b) { return {vabdq_u8(a.v, b.v)}; }
    static Vec max(Vec a, Vec b) { return {vmaxq_u8(a.v, b.v)}; }
};
template <> struct Vec<u16> {
    uint16x8_t v;
    static Vec load(const u16* p) { return {vld1q_u16(p)}; }
    void store(u16* p) const { vst1q_u16(p, v); }
    static Vec prevIn(Vec p, Vec c) { return {vextq_u16(p.v, c.v, 7)}; }
    static Vec absd(Vec a, Vec b) { return {vabdq_u16(a.v, b.v)}; }
    static Vec max(Vec a, Vec b) { return {vmaxq_u16(a.v, b.v)}; }
};
#else
template <class T> struct Vec {
    static constexpr int L = 32 / sizeof(T);
    typedef T R __attribute__((vector_size(32)));
    R v;
    static Vec load(const T* p) { Vec x; memcpy(&x.v, p, 32); return x; }
    void store(T* p) const { memcpy(p, &v, 32); }
    static Vec prevIn(Vec p, Vec c) { T t[2 * L]; memcpy(t, &p.v, 32); memcpy(t + L, &c.v, 32); return load(t + L - 1); }
    static Vec max(Vec a, Vec b) { return {a.v > b.v ? a.v : b.v}; }
    static Vec absd(Vec a, Vec b) { return {a.v > b.v ? a.v - b.v : b.v - a.v}; }
};
#endif
static const u32 F = 8;      // rows advanced per pass
static const u32 SLACK = 72; // history columns that a pass may leave unchecked at the left end (see deep())

// Advance F rows in place. Index = end column, so e[j] <- |e[j]-e[j-1]|. Covers [lo,hi) (multiples of 64),
// returns per-row maxima over it in mx[]. carry[] holds the preceding vector of every row.
template <class T> static inline void pass(T* e, u32 lo, u32 hi, Vec<T> (&carry)[F], u32 (&mx)[F]) {
    constexpr u32 L = sizeof(Vec<T>) / sizeof(T);
    Vec<T> acc[F], pv[F];
    for (u32 k = 0; k < F; k++) { acc[k] = Vec<T>::absd(carry[0], carry[0]); pv[k] = carry[k]; }
    for (u32 j = lo; j < hi; j += L) {
        Vec<T> c = Vec<T>::load(e + j);
#pragma GCC unroll 8
        for (u32 k = 0; k < F; k++) {
            Vec<T> d = Vec<T>::absd(c, Vec<T>::prevIn(pv[k], c));
            pv[k] = c; acc[k] = Vec<T>::max(acc[k], d); c = d;
        }
        c.store(e + j);
    }
    for (u32 k = 0; k < F; k++) { T t[L]; acc[k].store(t); mx[k] = rangeMax(t, L); carry[k] = pv[k]; }
}

struct Engine {
    Result& R;
    u64 from;
    bool atOrigin;               // no primes exist to the left
    std::vector<u8> g;           // half-gaps, 255 = see wide
    size_t n = 0, done = 0;      // filled, processed (columns < done are history)
    std::vector<std::pair<size_t, u16>> wide;
    u64 anchor = 0;              // prime just before column 0 of g
    u32 prevSettle; const size_t CAP;
    std::vector<u8> w8; std::vector<u16> w16;
    u8* a8; u16* a16;            // 64-byte aligned views

    Engine(Result& r, u64 from_, bool origin, size_t cap, u32 settled) : R(r), from(from_), atOrigin(origin), g(cap + 4096), prevSettle(settled), CAP(cap), w8(BLK + DMAX + 256), w16(BLK + DMAX + 256) {
        a8 = (u8*)(((uintptr_t)w8.data() + 63) & ~(uintptr_t)63); a16 = (u16*)(((uintptr_t)w16.data() + 63) & ~(uintptr_t)63);
    }

    u64 primeAt(size_t col) const { // prime ending column col
        u64 p = anchor; size_t wi = 0;
        for (size_t i = 0; i <= col; i++) {
            u32 h = g[i];
            if (h == 255) { while (wide[wi].first != i) wi++; h = wide[wi].second; }
            p += 2 * h;
        }
        return p;
    }
    void load16(size_t lo, size_t cnt) {
        for (size_t i = 0; i < cnt; i++) a16[i] = g[lo + i];
        for (auto it = std::lower_bound(wide.begin(), wide.end(), std::make_pair(lo, (u16)0)); it != wide.end() && it->first < lo + cnt; ++it) a16[it->first - lo] = it->second;
    }
    // First block of all: nothing to the left, so every entry is checked, one row at a time.
    u32 originTriangle(u32 cnt) {
        u32 m = rangeMax(a16, cnt), r = 0;
        while (m > 1) { if (r < DMAX) R.rowMax[r] = std::max<u16>(R.rowMax[r], (u16)m); if (++r >= cnt) return ~0u; m = stepRow(a16, cnt - r); }
        return r;
    }
    // General block: D history columns then cnt own ones, data in a16 (wide) or a8. Returns the own settle
    // row, or ~0 if D was not enough. Row r is valid for columns >= r. A pass starting at row r checks
    // columns >= ceil64(r+F) <= r+71, so once a row is all binary there, own columns stay binary
    // through row D-SLACK; the caller needs the previous block settled by then.
    u32 deep(u32 D, u32 cnt, bool isWide) {
        u32 hi = (D + cnt + 63) & ~63u, own = 0, r = 0;
        if (isWide) memset(a16 + D + cnt, 0, 2 * (hi - D - cnt)); else memset(a8 + D + cnt, 0, hi - D - cnt);
        u32 mo = isWide ? rangeMax(a16 + D, cnt) : rangeMax(a8 + D, cnt);
        R.rowMax[0] = std::max<u16>(R.rowMax[0], (u16)mo);
        if (mo > 1) own = 1;
        for (; r + F <= D - SLACK; r += F) {
            u32 h[F], o[F];
            if (isWide) passes(a16, r, D, hi, cnt, h, o); else passes(a8, r, D, hi, cnt, h, o);
            for (u32 k = 0; k < F; k++) {
                u32 row = r + k + 1;
                if (o[k] > 1) { own = row + 1; R.rowMax[row] = std::max<u16>(R.rowMax[row], (u16)o[k]); }
                else if (h[k] <= 1) return own;
            }
            if (isWide && h[F - 1] < 256 && o[F - 1] < 256) { // narrow; only unchecked columns (<= r+71, never relied on) can truncate
                for (u32 j = 0; j < hi; j++) a8[j] = (u8)a16[j];
                isWide = false;
            }
        }
        return ~0u;
    }
    template <class T> static void passes(T* e, u32 r, u32 D, u32 hi, u32 cnt, u32 (&h)[F], u32 (&o)[F]) {
        Vec<T> carry[F]; u32 junk[F];
        memset((void*)carry, 0, sizeof carry);
        u32 first = r & ~63u, chk = (r + F + 63) & ~63u;
        pass(e, first, chk, carry, junk);
        pass(e, chk, D, carry, h);
        u32 full = (D + cnt) & ~63u; // a partial last vector (chunk end) must not see padding
        pass(e, D, full, carry, o);
        if (full < hi) {
            u32 n = D + cnt - full; T t[64 + F]; T left[F + 64];
            // rebuild the F columns before `full` at row r from carry[k]: do the tail one row at a time
            constexpr u32 L = sizeof(Vec<T>) / sizeof(T);
            memcpy(t, e + full, n * sizeof(T));
            for (u32 k = 0; k < F; k++) {
                carry[k].store(left); T p = left[L - 1];
                for (u32 i = 0; i < n; i++) { T c = t[i]; t[i] = c > p ? c - p : p - c; p = c; o[k] = std::max<u32>(o[k], t[i]); }
            }
            memcpy(e + full, t, n * sizeof(T));
        }
    }

    void block(size_t b0, u32 cnt) {
        auto wit = std::lower_bound(wide.begin(), wide.end(), std::make_pair(b0 > DMAX ? b0 - DMAX : 0, (u16)0));
        const bool atOriginBlock = atOrigin && b0 == 0;
        u32 D = atOriginBlock ? 0 : 512;
        while (!atOriginBlock && D < DMAX && prevSettle > D - SLACK) D *= 2;
        u32 settle;
        for (;;) {
            if (D > b0) throw std::runtime_error("not enough history");
            size_t lo = b0 - D;
            auto w = wit; while (w != wide.end() && w->first < lo) ++w;
            bool isWide = w != wide.end() && w->first < b0 + cnt;
            if (isWide || atOriginBlock) load16(lo, D + cnt); else memcpy(a8, g.data() + lo, D + cnt);
            settle = atOriginBlock ? originTriangle(cnt) : deep(D, cnt, isWide);
            if (settle != ~0u) break;
            if (atOriginBlock || D >= DMAX) throw std::runtime_error("block did not settle within DMAX rows - investigate!");
            D *= 2;
        }
        prevSettle = settle;
        R.tailSettle = settle > 440 ? columnSettle(b0 + cnt - 1, settle) : 0;
        u32 G = settle + 1;
        R.blockDepth[G]++;
        if ((G > R.depth && G >= R.floor) || G >= EVENT_DEPTH) witness(b0, D, cnt, settle);
    }
    u32 columnSettle(size_t col, u32 settle) { // exact settle row of one column, given a bound
        u32 L = (u32)std::min<size_t>(settle + 1, col + 1), s = 0;
        load16(col + 1 - L, L);
        if (a16[L - 1] > 1) s = 1;
        for (u32 k = 1; k < L; k++) { stepRow(a16, L - k); if (a16[L - 1 - k] > 1) s = k + 1; }
        return s;
    }
    void witness(size_t b0, u32 D, u32 cnt, u32 settle) {
        if (settle == 0) return;
        size_t lo = b0 - D; u32 len = D + cnt, r = settle - 1;
        load16(lo, len);
        u32 gap = 0;
        for (u32 k = 1; k <= r; k++) stepRow(a16, len - k);
        for (u32 i = D > r ? D - r : 0; i < len - r; i++) if (a16[i] > 1) {
            u32 v = a16[i]; size_t col = lo + i + r;
            load16(lo + i, r + 1);
            gap = 2 * rangeMax(a16, r + 1);
            u64 at = primeAt(col);
            if (settle + 1 > R.depth) { R.depth = settle + 1; R.depthValue = 2 * v; R.depthAt = at; }
            if (settle + 1 >= EVENT_DEPTH) R.events.push_back({settle + 1, at, gap});
            return;
        }
        throw std::runtime_error("witness not found");
    }
    void histogram(size_t a, size_t b) {
        u64 h[4][256] = {};
        size_t i = a;
        for (; i + 4 <= b; i += 4) { h[0][g[i]]++; h[1][g[i + 1]]++; h[2][g[i + 2]]++; h[3][g[i + 3]]++; }
        for (; i < b; i++) h[0][g[i]]++;
        u32 top = 0;
        for (int k = 0; k < 255; k++) { u64 c = h[0][k] + h[1][k] + h[2][k] + h[3][k]; R.gapHist[k] += c; if (c) top = k; }
        size_t topCol = ~(size_t)0;
        for (auto& w : wide) if (w.first >= a && w.first < b) { R.gapHist[w.second]++; if (w.second > top) { top = w.second; topCol = w.first; } }
        if (2 * top > R.maxGap) {
            if (topCol == ~(size_t)0) topCol = std::find(g.begin() + a, g.begin() + b, (u8)top) - g.begin();
            R.maxGap = 2 * top; R.maxGapAt = primeAt(topCol) - 2 * top;
        }
    }
    // Process everything available (whole blocks only unless final), then drop old history.
    void drain(bool final, u64 last) {
        auto t0 = Clock::now();
        size_t start = done;
        while (n - done >= BLK || (final && n > done)) {
            u32 c = (u32)std::min<size_t>(BLK, n - done);
            block(done, c); done += c;
        }
        if (done > start) histogram(start, done);
        if (!final && done > DMAX) {
            size_t cut = done - DMAX;
            u64 p = last; // prime ending column n-1; walk back to the one ending column cut-1
            auto w = wide.rbegin();
            for (size_t i = n; i-- > cut;) { u32 h = g[i]; if (h == 255) { h = w->second; ++w; } p -= 2 * h; }
            anchor = p;
            memmove(g.data(), g.data() + cut, n - cut);
            size_t k = 0;
            for (auto& w : wide) if (w.first >= cut) wide[k++] = {w.first - cut, w.second};
            wide.resize(k);
            n -= cut; done -= cut;
        }
        R.secsDiff += since(t0);
    }
};

// ---------------------------------------------------------------- one chunk: columns with p_j in [from,to)
template <class Source> static Result runChunk(Source& sv, u64 from, u64 to, size_t cap = 1 << 22, u32 settled = DMAX, u32 floor = 0) {
    auto t0 = Clock::now();
    Result R; R.from = from; R.to = to; R.floor = floor;
    const bool origin = from == 0;
    if (!origin && from < 8 * LEAD) throw std::runtime_error("chunk start must be 0 or >= 2^23");
    Engine en(R, from, origin, cap, settled);
    u64 prev = 0; bool have = false, ownStarted = false;
    if (origin) { // columns for 5; 2 and 3 have no half-gap column
        prev = 3; have = true; en.anchor = 3;
        if (to > 5) { en.g[en.n++] = 1; prev = 5; }
        ownStarted = true;
        R.firstPrime = 2;
    }
    u64 total = 0;
    while (sv.byte0 < sv.endByte) {
        u32 len = sv.segment();
        u64 segLo = sv.byte0 * 30;
        // mask numbers >= to in the final bytes
        if (sv.byte0 + len >= sv.endByte)
            for (u64 b = sv.endByte >= sv.byte0 + 2 ? sv.endByte - 2 : sv.byte0; b < sv.endByte; b++)
                for (int k = 0; k < 8; k++) if (b * 30 + RES[k] >= to) sv.s[b - sv.byte0] &= ~(1 << k);
        const u32 words = (len + 7) / 8;
        u32 w = 0;
        while (w < words) {
            u32 stop = words;
            if (!ownStarted) stop = (u32)std::min<u64>(words, from > segLo ? (from - segLo) / 240 : 0);
            // each word adds at most 64 columns
            stop = (u32)std::min<u64>(stop, w + (en.CAP - en.n) / 64);
            u8* g = en.g.data(); size_t n = en.n;
            for (; w < stop; w++) {
                u64 x; memcpy(&x, sv.s + 8 * (size_t)w, 8);
                if (!x) continue;
                u64 base = segLo + 240 * (u64)w;
                u32 f = BITPOS[__builtin_ctzll(x)], l = BITPOS[63 - __builtin_clzll(x)], c = (u32)__builtin_popcountll(x);
                if (__builtin_expect(!have, 0)) { prev = base + f; en.anchor = prev; have = true; x &= x - 1; if (!x) continue; f = BITPOS[__builtin_ctzll(x)]; c--; }
                u64 h = (base + f - prev) / 2;
#ifdef USE_AVX512
                __m512i pos = _mm512_maskz_compress_epi8(x, _mm512_loadu_si512(BITPOS));
                __m512i shifted = _mm512_permutexvar_epi8(_mm512_loadu_si512(SHIFT1), pos);
                __m512i d = _mm512_and_si512(_mm512_srli_epi16(_mm512_sub_epi8(pos, shifted), 1), _mm512_set1_epi8(0x7F));
                _mm512_storeu_si512(g + n, d);
#else
                { u64 y = x & (x - 1); u32 last = f; size_t k = n + 1; while (y) { u32 q = BITPOS[__builtin_ctzll(y)]; g[k++] = (u8)((q - last) / 2); last = q; y &= y - 1; } }
#endif
                if (__builtin_expect(h >= 255, 0)) { g[n] = 255; en.wide.push_back({n, (u16)h}); }
                else g[n] = (u8)h;
                n += c; prev = base + l;
            }
            en.n = n;
            if (!ownStarted && w < words) { // the word containing `from`: go bit by bit
                u64 x; memcpy(&x, sv.s + 8 * (size_t)w, 8);
                u64 base = segLo + 240 * (u64)w; w++;
                for (; x; x &= x - 1) {
                    u64 p = base + BITPOS[__builtin_ctzll(x)];
                    if (p >= from && !ownStarted) { ownStarted = true; en.done = en.n; R.firstPrime = p; }
                    u64 h = (p - prev) / 2;
                    if (h >= 255) { en.g[en.n] = 255; en.wide.push_back({en.n, (u16)h}); } else en.g[en.n] = (u8)h;
                    en.n++; prev = p;
                }
                if (!ownStarted && base + 240 >= from) { ownStarted = true; en.done = en.n; }
            }
            if (ownStarted && en.n + 64 > en.CAP) en.drain(false, prev);
        }
        if (ownStarted && en.n - en.done >= (1u << 18)) en.drain(false, prev);
        sv.advance();
    }
    en.drain(true, prev);
    for (u64 c : R.gapHist) total += c;
    R.primes = total + (origin ? (to > 3 ? 2 : to > 2 ? 1 : 0) : 0);
    R.lastPrime = prev;
    R.secs = since(t0);
    return R;
}

static Result runChunk(u64 from, u64 to) {
    auto t0 = Clock::now();
    Sieve sv(from ? (from - std::min(from, LEAD)) / 30 : 0, (to + 29) / 30);
    Result r = runChunk(sv, from, to);
    r.secs = since(t0);
    return r;
}
#ifndef __APPLE__
#include "gpu.h"
#endif

// ---------------------------------------------------------------- output
static std::string toJson(const Result& r) {
    char b[512]; std::string s;
    snprintf(b, sizeof b, "{\"from\":%" PRIu64 ",\"to\":%" PRIu64 ",\"primes\":%" PRIu64 ",\"last_prime\":%" PRIu64 ",\"depth\":%u,\"depth_value\":%u,\"depth_at\":%" PRIu64 ",\"max_gap\":%u,\"max_gap_at\":%" PRIu64 ",\"secs\":%.2f,\"secs_diff\":%.2f",
             r.from, r.to, r.primes, r.lastPrime, r.depth, r.depthValue, r.depthAt, r.maxGap, r.maxGapAt, r.secs, r.secsDiff);
    s = b;
    s += ",\"row_max\":[";   // row_max[k-1] = largest entry of a_k
    size_t n = r.rowMax.size(); while (n && r.rowMax[n - 1] <= 1) n--;
    for (size_t i = 0; i < n; i++) s += (i ? "," : "") + std::to_string(2 * r.rowMax[i]);
    s += "],\"gap_hist\":{"; bool f = true;
    for (size_t i = 0; i < r.gapHist.size(); i++) if (r.gapHist[i]) { s += (f ? "\"" : ",\"") + std::to_string(2 * i) + "\":" + std::to_string(r.gapHist[i]); f = false; }
    s += "},\"block_depth\":{"; f = true;
    for (auto& k : r.blockDepth) { s += (f ? "\"" : ",\"") + std::to_string(k.first) + "\":" + std::to_string(k.second); f = false; }
    s += "},\"events\":["; f = true;
    for (auto& e : r.events) { s += (f ? "[" : ",[") + std::to_string(e.depth) + "," + std::to_string(e.at) + "," + std::to_string(e.gap) + "]"; f = false; }
    return s + "]}";
}
static u64 parseNum(const std::string& t) { // 123, 1e18, 25e15, 1.5e15 (exact)
    size_t e = t.find_first_of("eE"); std::string m = t.substr(0, e); int x = e == std::string::npos ? 0 : atoi(t.c_str() + e + 1);
    size_t d = m.find('.'); if (d != std::string::npos) { x -= (int)(m.size() - d - 1); m.erase(d, 1); }
    u64 v = strtoull(m.c_str(), nullptr, 10);
    if (x < 0) throw std::runtime_error("bad number " + t);
    while (x--) if (__builtin_mul_overflow(v, (u64)10, &v)) throw std::runtime_error("number too large: " + t);
    return v;
}
// Left edge, directly: a_k(1) = 1 for 1 <= k <= DMAX.
static void checkLeftEdge() {
    std::vector<u32> a;
    for (u32 n = 2; a.size() < DMAX + 1; n++) { bool p = true; for (u32 q : a) { if (q * q > n) break; if (n % q == 0) { p = false; break; } } if (p) a.push_back(n); }
    for (u32 k = 1; k <= DMAX; k++) {
        for (u32 i = 0; i + k <= DMAX; i++) a[i] = a[i] > a[i + 1] ? a[i] - a[i + 1] : a[i + 1] - a[i];
        if (a[0] != 1) throw std::runtime_error("left edge is not 1 at order " + std::to_string(k));
    }
}

int main(int argc, char** argv) try {
    if (argc < 2) {
        puts("gilbreath run  --from A --to B [--chunk C] [--threads T] [--out FILE]   verify primes in [A,B)\n"
             "gilbreath gpu  --from A --to B [--chunk C] [--threads T] [--out FILE] [--ptx FILE] [--device N] [--split P] [--sub N] [--timing 1]   A >= 1e14\n"
             "gilbreath near P [--radius R]                                          depth around P (e.g. a known big gap)\n"
             "  common: [--seg KiB] [--tile KiB] [--events DEPTH]      numbers accept 1e18, 1.5e15");
        return 1;
    }
    std::string cmd = argv[1], out, ptx = "build/sieve.ptx"; int device = 0, timing = 0; u32 split = 8000000, sub = 8; std::vector<u64> pts;
    u64 from = 0, to = 0, chunk = 0, radius = 4000000; unsigned threads = std::thread::hardware_concurrency();
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0)) { pts.push_back(parseNum(a)); continue; }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
        std::string v = argv[++i];
        if (a == "--from") from = parseNum(v); else if (a == "--to") to = parseNum(v); else if (a == "--chunk") chunk = parseNum(v);
        else if (a == "--threads") threads = (unsigned)parseNum(v); else if (a == "--out") out = v; else if (a == "--radius") radius = parseNum(v);
        else if (a == "--seg") SEG = 1024 * (u32)parseNum(v); else if (a == "--tile") TILE = 1024 * (u32)parseNum(v); else if (a == "--events") EVENT_DEPTH = (u32)parseNum(v);
        else if (a == "--ptx") ptx = v; else if (a == "--device") device = atoi(v.c_str()); else if (a == "--split") split = (u32)parseNum(v); else if (a == "--sub") sub = (u32)parseNum(v); else if (a == "--timing") timing = atoi(v.c_str());
        else throw std::runtime_error("unknown option " + a);
    }
    if (SEG & (SEG - 1) || TILE & (TILE - 1) || TILE > SEG || SEG > (1u << 20) || SEG < 65536) throw std::runtime_error("bad --seg/--tile");
    initTables(); initPre(); checkLeftEdge();
    if (cmd == "near") {
        for (u64 p : pts) to = std::max(to, p + radius);
        makeBase(isqrt64(to) + 1);
        for (u64 p : pts) { Result r = runChunk(p - radius, p + radius); printf("%" PRIu64 "  depth %u  (value %u, support ends at %" PRIu64 ")  largest gap %u at %" PRIu64 "\n", p, r.depth, r.depthValue, r.depthAt, r.maxGap, r.maxGapAt); fflush(stdout); }
        return 0;
    }
    const bool gpu = cmd == "gpu";
    if ((cmd != "run" && !gpu) || to <= from) throw std::runtime_error("nothing to do");
    if (to > 18000000000000000000ull) throw std::runtime_error("limit is 1.8e19");
    if (gpu && (from < 100000000000000ull || split < 3000000 || split >= (1u << 24))) throw std::runtime_error("gpu needs --from >= 1e14 and --split in [3e6, 2^24)");
    if (gpu && !chunk) chunk = 10000000000000ull;
    if (!chunk) chunk = std::max<u64>((to - from + threads - 1) / threads, 10000000);
    if (chunk < 8 * LEAD) throw std::runtime_error("--chunk must be at least 2^23");
    auto t0 = Clock::now();
    makeBase(std::max<u64>(isqrt64(to + 10000000000ull) + 1, gpu ? split : 0));
    std::vector<std::pair<u64, u64>> work; std::set<std::pair<u64, u64>> have;
    if (!out.empty()) if (FILE* f = fopen(out.c_str(), "r")) { // resume: skip complete lines
        std::string line; int c;
        while ((c = fgetc(f)) != EOF) { if (c != '\n') { line += (char)c; continue; } u64 a, b; if (sscanf(line.c_str(), "{\"from\":%" SCNu64 ",\"to\":%" SCNu64, &a, &b) == 2 && line.size() > 2 && line.substr(line.size() - 2) == "]}") have.insert({a, b}); line.clear(); }
        fclose(f);
    }
    size_t skipped = 0;
    for (u64 a = from; a < to;) { u64 b = to - a <= chunk ? to : a + chunk; if (!have.count({a, b})) work.push_back({a, b}); else skipped++; a = b; }
    FILE* fo = out.empty() ? nullptr : fopen(out.c_str(), "ab");
    if (!out.empty() && !fo) throw std::runtime_error("cannot open " + out);
    if (fo) if (FILE* f = fopen(out.c_str(), "rb")) { // a killed run may have left half a line; close it off
        if (!fseek(f, -1, SEEK_END) && fgetc(f) != '\n') fputc('\n', fo);
        fclose(f);
    }
    std::atomic<size_t> next{0}; std::mutex mu; std::atomic<bool> failed{false};
    u64 primes = 0, ints = 0, twins = 0; u32 depth = 0, gap = 0; u64 depthAt = 0, gapAt = 0; double diff = 0, cpu = 0; size_t doneN = 0, redone = 0;
    auto tw = Clock::now();
#ifndef __APPLE__
    std::unique_ptr<GpuSieve> gs;
    if (gpu) {
        std::string src; FILE* f = fopen(ptx.c_str(), "rb"); if (!f) throw std::runtime_error("cannot read " + ptx);
        for (int c; (c = fgetc(f)) != EOF;) src += (char)c;
        fclose(f);
        gs.reset(new GpuSieve(device, src, to + 10000000000ull, split, threads)); gs->timing = timing;
        gs->sub = sub;
#ifdef _WIN32
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); // no sleep while running; the screen may still turn off
#endif
        fprintf(stderr, "%s: %u sieving primes, %u large primes, %.2f GB cofactor table\n", gs->cu.name.c_str(), gs->n, gs->nBig, gs->qBytes / 1e9);
        tw = Clock::now();
    }
#endif
    auto doChunk = [&](u64 a, u64 b) {
#ifndef __APPLE__
        if (gpu) return gpuChunk(*gs, a, b, threads);
#endif
        return runChunk(a, b);
    };
    auto worker = [&] {
        for (size_t i; !failed && (i = next++) < work.size();) try {
            Result r = doChunk(work[i].first, work[i].second);
            std::lock_guard<std::mutex> l(mu);
            if (fo) { std::string s = toJson(r) + "\n"; fwrite(s.data(), 1, s.size(), fo); fflush(fo); }
            primes += r.primes; ints += r.to - r.from; twins += r.gapHist[1]; diff += r.secsDiff; cpu += r.secs; redone += r.redone;
            if (r.depth > depth || (r.depth == depth && r.depthAt < depthAt)) { depth = r.depth; depthAt = r.depthAt; }
            if (r.maxGap > gap || (r.maxGap == gap && r.maxGapAt < gapAt)) { gap = r.maxGap; gapAt = r.maxGapAt; }
            if ((++doneN % 16 == 0 || gpu) && fo) {
                size_t all = work.size() + skipped, left = work.size() - doneN; double hours = since(tw) / doneN * left / 3600;
                fprintf(stderr, "%6.2f%% done, reached %.6g, %.3g integers/s, %.0f d %.1f h left | since start: deepest %u, biggest gap %u\n", 100.0 * (all - left) / all, (double)r.to,
                        (double)ints / since(tw), std::floor(hours / 24), hours - 24 * std::floor(hours / 24), depth, gap);
            }
        } catch (const std::exception& e) { failed = true; std::lock_guard<std::mutex> l(mu); fprintf(stderr, "FAILED chunk %" PRIu64 "..%" PRIu64 ": %s\n", work[i].first, work[i].second, e.what()); }
    };
    std::vector<std::thread> th;
    if (gpu) worker(); // one chunk at a time; threads are used inside it
    else for (unsigned t = 0; t < threads; t++) th.emplace_back(worker);
    for (auto& t : th) t.join();
#ifndef __APPLE__
    if (gpu && timing) printf("gpu seconds: class sieve %.2f, transpose %.2f, semiprimes %.2f, triangles %.2f, transfer %.2f\n", gs->tm[0], gs->tm[1], gs->tm[2], gs->tm[3], gs->tm[4]);
#endif
    if (fo) fclose(fo);
    if (failed) return 2;
    double s = since(tw);
    printf("chunks %zu (skipped %zu)  primes %" PRIu64 "  twins %" PRIu64 "\ndepth %u (ends %" PRIu64 ")  max gap %u (after %" PRIu64 ")\n%.2f s + %.2f s base primes, %.4g integers/s, difference stage %.1f%% of cpu, neighbour re-checks %zu\n",
           work.size(), have.size(), primes, twins, depth, depthAt, gap, gapAt, s, std::chrono::duration<double>(tw - t0).count(), (double)ints / s, 100 * diff / std::max(cpu, 1e-9), redone);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
