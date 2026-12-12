// GPU pipeline, talking to the NVIDIA driver directly (no CUDA toolkit needed to build or run). See sieve.cu.
#pragma once
#include <condition_variable>
#include <deque>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

struct Cuda {
    typedef unsigned long long Ptr;
    int (*Init)(unsigned); int (*DeviceGet)(int*, int); int (*DeviceGetName)(char*, int, int);
    int (*CtxCreate)(void**, unsigned, int); int (*CtxSync)(); int (*ModuleLoad)(void**, const void*, unsigned, int*, void**);
    int (*GetFunction)(void**, void*, const char*); int (*MemAlloc)(Ptr*, size_t); int (*HtoD)(Ptr, const void*, size_t); int (*DtoH)(void*, Ptr, size_t);
    int (*HostAlloc)(void**, size_t, unsigned);
    int (*Launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    void* mod = nullptr; std::string name;
    static void ck(int r, const char* what) { if (r) throw std::runtime_error(std::string("CUDA error ") + std::to_string(r) + " in " + what); }
    Cuda(int dev, const std::string& ptx) {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvcuda.dll");
        auto sym = [&](const char* n) { return (void*)GetProcAddress(h, n); };
#else
        void* h = dlopen("libcuda.so.1", RTLD_NOW);
        auto sym = [&](const char* n) { return dlsym(h, n); };
#endif
        if (!h) throw std::runtime_error("NVIDIA driver library not found");
        auto get = [&](auto& f, const char* n) { void* p = sym(n); if (!p) throw std::runtime_error(std::string("driver lacks ") + n); memcpy((void*)&f, &p, sizeof p); };
        get(Init, "cuInit"); get(DeviceGet, "cuDeviceGet"); get(DeviceGetName, "cuDeviceGetName"); get(CtxCreate, "cuCtxCreate_v2"); get(CtxSync, "cuCtxSynchronize");
        get(ModuleLoad, "cuModuleLoadDataEx"); get(GetFunction, "cuModuleGetFunction"); get(MemAlloc, "cuMemAlloc_v2"); get(HtoD, "cuMemcpyHtoD_v2"); get(DtoH, "cuMemcpyDtoH_v2");
        get(HostAlloc, "cuMemHostAlloc"); get(Launch, "cuLaunchKernel");
        int d; void* ctx; char nm[128] = {};
        ck(Init(0), "cuInit"); ck(DeviceGet(&d, dev), "cuDeviceGet"); DeviceGetName(nm, 127, d); name = nm;
        ck(CtxCreate(&ctx, 4 /* blocking sync */, d), "cuCtxCreate");
        ck(ModuleLoad(&mod, ptx.c_str(), 0, nullptr, nullptr), "loading kernels");
    }
    void* fn(const char* n) { void* f; ck(GetFunction(&f, mod, n), n); return f; }
    Ptr alloc(size_t n) { Ptr p; ck(MemAlloc(&p, n), "GPU memory allocation"); return p; }
    template <class T> Ptr upload(const std::vector<T>& v) { Ptr p = alloc(std::max<size_t>(v.size(), 1) * sizeof(T)); if (!v.empty()) ck(HtoD(p, v.data(), v.size() * sizeof(T)), "upload"); return p; }
    template <class... A> void run(void* f, unsigned blocks, unsigned threads, A... a) { void* args[] = {(void*)&a...}; ck(Launch(f, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel"); }
    void sync() { ck(CtxSync(), "kernel"); }
};

struct GpuSieve {
    static constexpr u32 M = 30030, K = 1u << 18, NCLS = 5760;
    static constexpr u64 W = (u64)M * K, WB = W / 30; // integers and bytes per window
    Cuda cu; void *fPrep, *fSieve, *fTrans, *fSemi, *fTri, *fGather;
    Cuda::Ptr dP, dInv, dFi, dC, dCls, dMap, dBits, dOut, dBig, dQ, dErr, dSettle, dHist, dList, dPack = 0; size_t packCap = 0;
    u32 n1 = 0, n2 = 0, n = 0, nBig = 0; u64 qBytes; u64 top;
    double tm[5] = {}; bool timing = false; u32 sub = 8;
    // Windows overlap by OV bytes so every region has its lead-in; regions are REG bytes starting at OV.
    static constexpr u32 OV = 64 * 1001, REG = 8192, NREG = (u32)((WB - OV) / REG) - 1, PLEAD = 4400, PACK = PLEAD + 2 * REG; // gathered: lead-in, region, right neighbour

    GpuSieve(int dev, const std::string& ptx, u64 top_, u32 T, unsigned threads) : cu(dev, ptx), top(top_) {
        fPrep = cu.fn("prepare"); fSieve = cu.fn("classSieve"); fTrans = cu.fn("transpose"); fSemi = cu.fn("semiprimes"); fTri = cu.fn("triangles"); fGather = cu.fn("gather");
        std::vector<u32> P, inv, big; std::vector<float> fi;
        for (u32 p : {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}) P.push_back(p);
        u64 root = isqrt64(top);
        for (u32 p : BASE) { if (p <= T) P.push_back(p); else if (p <= root) big.push_back(p); }
        for (u32 p : P) {
            long long a = M % p, b = p, x = 1, y = 0;
            while (b) { long long q = a / b, t = a - q * b; a = b; b = t; t = x - q * y; x = y; y = t; }
            u32 v = (u32)((x % (long long)p + p) % p);
            inv.push_back(v); fi.push_back((float)((double)v / p));
            if (p < 1024) n1++;
            if (p < K) n2++;
        }
        n = (u32)P.size(); nBig = (u32)big.size();
        // table of cofactor primes q <= top/T (mod-30 bitmap), built with the CPU sieve
        u64 qTop = nBig ? top / big[0] + 100000 : 1000;
        qBytes = (qTop / 30 / SEG + 1) * SEG;
        dQ = cu.alloc(qBytes);
        const u64 part = 64ull * SEG, batch = 8 * part; // built and uploaded in 256 MB pieces to keep host memory low
        std::vector<u8> q(std::min(batch, qBytes));
        for (u64 b0 = 0; b0 < qBytes; b0 += batch) {
            const u64 b1 = std::min(b0 + batch, qBytes); std::atomic<u64> next{0}; std::vector<std::thread> th;
            for (unsigned t = 0; t < threads; t++) th.emplace_back([&] {
                for (u64 a; (a = b0 + part * next++) < b1;) { Sieve s(a, std::min(a + part, b1)); for (; s.byte0 < s.endByte; s.advance()) { u32 l = s.segment(); memcpy(&q[s.byte0 - b0], s.s, l); } }
            });
            for (auto& t : th) t.join();
            Cuda::ck(cu.HtoD(dQ + b0, q.data(), b1 - b0), "upload");
        }
        std::vector<u16> cls, map(1001 * 8, 0xFFFF);
        for (u32 r = 1; r < M; r++) if (r % 2 && r % 3 && r % 5 && r % 7 && r % 11 && r % 13) { map[r / 30 * 8 + RIDX[r % 30]] = (u16)cls.size(); cls.push_back((u16)r); }
        dP = cu.upload(P); dInv = cu.upload(inv); dFi = cu.upload(fi); dC = cu.alloc(4ull * n); dCls = cu.upload(cls); dMap = cu.upload(map);
        dBig = cu.upload(big); dBits = cu.alloc((size_t)NCLS * K / 8); dOut = cu.alloc(WB); dErr = cu.upload(std::vector<u32>{0});
        dSettle = cu.alloc(2 * NREG); dHist = cu.alloc(1024); dList = cu.alloc(4 * NREG);
    }
    Clock::time_point tl;
    void lap(int i) { if (timing) { cu.sync(); tm[i] += since(tl); tl = Clock::now(); } }
    void window(u64 lo) { // sieve [lo, lo+W) into dOut; lo must be a multiple of M
        u64 K0 = lo / M; tl = Clock::now();
        cu.run(fPrep, (n + 255) / 256, 256, dP, dC, n, K0);
        cu.run(fSieve, NCLS, 256, dP, dInv, dFi, dC, n1, n2, n, dCls, dBits); lap(0);
        cu.run(fTrans, K / 32, 256, dBits, dMap, dOut); lap(1);
        for (u32 i = 0; nBig && i < sub; i++) cu.run(fSemi, (nBig + 255) / 256, 256, dBig, nBig, dQ, qBytes, lo + i * (W / sub), W / sub, dOut + i * (WB / sub), dErr);
        lap(2);
    }
    void triangles(u32 r0, u32 nreg, std::vector<u16>& settle, std::vector<u32>& hist) {
        hist.assign(256, 0); settle.resize(nreg);
        Cuda::ck(cu.HtoD(dHist, hist.data(), 1024), "upload");
        u32 per = 8, ov = OV + r0 * REG;
        cu.run(fTri, (nreg + per - 1) / per, 256, dOut, ov, nreg, per, dSettle, dHist); lap(3);
        Cuda::ck(cu.DtoH(settle.data(), dSettle, 2 * nreg), "download"); Cuda::ck(cu.DtoH(hist.data(), dHist, 1024), "download");
        u32 e = 0; Cuda::ck(cu.DtoH(&e, dErr, 4), "download"); if (e) throw std::runtime_error("cofactor table too small");
    }
    void gather(u32 r0, const std::vector<u32>& list, std::vector<u8>& host) {
        if (list.empty()) return;
        u32 cnt = (u32)list.size(), ov = OV + r0 * REG, lead = PLEAD; size_t bytes = (size_t)cnt * PACK;
        if (bytes > packCap) { packCap = bytes * 2; dPack = cu.alloc(packCap); } // grows a handful of times at most
        host.resize(bytes);
        Cuda::ck(cu.HtoD(dList, list.data(), 4 * cnt), "upload");
        cu.run(fGather, cnt, 128, dOut, ov, dList, cnt, lead, dPack);
        Cuda::ck(cu.DtoH(host.data(), dPack, bytes), "download"); lap(4);
    }
    std::vector<u8> fetch(u64 byte, u64 len) { std::vector<u8> v(len); Cuda::ck(cu.DtoH(v.data(), dOut + byte, len), "download"); return v; }
};

// Segment source reading from a finished bitmap, for runChunk().
struct BitmapSource {
    u64 byte0, endByte; const u8* data; u64 dataByte; std::vector<u8> buf; u8* s;
    BitmapSource(const u8* d, u64 dByte, u64 from, u64 to, u64 lead = LEAD) : byte0((from - lead) / 30), endByte((to + 29) / 30), data(d), dataByte(dByte), buf(std::min<u64>(SEG, endByte - byte0) + 72), s(buf.data()) {}
    u32 segment() { u32 l = (u32)std::min<u64>(SEG, endByte - byte0); memcpy(s, data + (byte0 - dataByte), l); memset(s + l, 0, 64); return l; }
    void advance() { byte0 += SEG; }
};

static void deeper(Result& a, const Result& b) { // take only depth information from b
    if (b.depth > a.depth || (b.depth == a.depth && b.depthAt < a.depthAt)) { a.depth = b.depth; a.depthAt = b.depthAt; a.depthValue = b.depthValue; }
    for (size_t i = 0; i < a.rowMax.size(); i++) a.rowMax[i] = std::max(a.rowMax[i], b.rowMax[i]);
    for (auto& e : b.events) if (std::none_of(a.events.begin(), a.events.end(), [&](auto& x) { return x.at == e.at; })) a.events.push_back(e);
}
static void mergeInto(Result& a, const Result& b) {
    a.redone += b.redone;
    a.primes += b.primes; a.lastPrime = std::max(a.lastPrime, b.lastPrime); a.secsDiff += b.secsDiff;
    if (b.maxGap > a.maxGap || (b.maxGap == a.maxGap && b.maxGapAt < a.maxGapAt)) { a.maxGap = b.maxGap; a.maxGapAt = b.maxGapAt; }
    if (b.depth > a.depth || (b.depth == a.depth && b.depthAt < a.depthAt)) { a.depth = b.depth; a.depthAt = b.depthAt; a.depthValue = b.depthValue; }
    for (size_t i = 0; i < a.gapHist.size(); i++) a.gapHist[i] += b.gapHist[i];
    for (size_t i = 0; i < a.rowMax.size(); i++) a.rowMax[i] = std::max(a.rowMax[i], b.rowMax[i]);
    for (auto& k : b.blockDepth) a.blockDepth[k.first] += k.second;
    a.events.insert(a.events.end(), b.events.begin(), b.events.end());
}

// One chunk. The GPU sieves windows and runs the triangles; regions it flags (a half-gap above 254, or depth
// above SEND) and the odd ends of each window go to CPU threads, which use the exact engine.
// Regions kept on the GPU have entries <= 508 in rows below SEND and 0/2 from there on, so row_max is exact
// wherever it exceeds 508 and for every row from SEND onwards.
static Result gpuChunk(GpuSieve& gs, u64 from, u64 to, unsigned threads) {
    typedef GpuSieve G;
    const u32 SEND = 400, LIMIT = 500, WIDE = 0x8000, BAD = 0x4000, DEEP = 0x2000;
    const u64 RI = 30ull * G::REG, PL = 30ull * (G::PLEAD - 8);
    auto t0 = Clock::now();
    Result R; R.from = from; R.to = to;
    struct Task { std::shared_ptr<std::vector<u8>> data; u64 first, count, lo; std::shared_ptr<std::vector<u32>> list; bool full; u64 a, b; };
    std::deque<Task> q; std::mutex mu; std::condition_variable cvT, cvF; size_t inflight = 0; bool end = false; std::string err;
    std::vector<u64> redo; // regions to the right of a late window head or of two late regions in a row
    std::vector<std::thread> th;
    for (unsigned t = 0; t < threads; t++) th.emplace_back([&] {
        for (;;) {
            Task k;
            { std::unique_lock<std::mutex> l(mu); cvT.wait(l, [&] { return end || !q.empty(); }); if (q.empty()) return; k = q.front(); q.pop_front(); }
            try {
                if (k.full) { // everything in [a,b) is counted here
                    BitmapSource src(k.data->data(), k.lo, k.a, k.b); Result r = runChunk(src, k.a, k.b, 1 << 18);
                    std::lock_guard<std::mutex> l(mu); mergeInto(R, r);
                    if (k.count && r.tailSettle > LIMIT) redo.push_back(k.b);
                } else {
                    Result sum; u32 best; { std::lock_guard<std::mutex> l(mu); best = R.depth; }
                    for (u64 i = k.first; i < k.first + k.count; i++) {
                        u64 a = k.lo + (*k.list)[i] * RI;
                        BitmapSource src(k.data->data() + i * G::PACK, a / 30 - G::PLEAD, a, a + RI, PL);
                        Result r = runChunk(src, a, a + RI, 1 << 15, LIMIT, best); // D = 1024: needs the left neighbour settled by row 952
                        // The right neighbour was examined with D >= 512. If our last column settles too late for
                        // that, redo both as one block (its extra data is at hand). If the neighbour's own last
                        // column is late too (a second deep spot next door), the region after it is redone below.
                        if (r.tailSettle > LIMIT && a + RI < k.b) {
                            BitmapSource s2(k.data->data() + i * G::PACK, a / 30 - G::PLEAD, a, a + 2 * RI, PL);
                            Result p = runChunk(s2, a, a + 2 * RI, 1 << 15, LIMIT, best);
                            if (p.tailSettle > LIMIT && a + 2 * RI < k.b) {
                                std::lock_guard<std::mutex> l(mu); redo.push_back(a + 2 * RI);
                                fprintf(stderr, "note: two late regions in a row from %" PRIu64 " (rows %u and %u); re-checking the next one\n", a, r.tailSettle, p.tailSettle);
                            }
                            r.depth = 0; r.events.clear(); r.redone = 1;
                            deeper(r, p);
                        }
                        std::fill(r.gapHist.begin(), r.gapHist.begin() + 255, 0); r.primes = 0; // counted on the GPU
                        mergeInto(sum, r);
                    }
                    std::lock_guard<std::mutex> l(mu); mergeInto(R, sum);
                }
            } catch (const std::exception& e) { std::lock_guard<std::mutex> l(mu); err = e.what(); }
            { std::lock_guard<std::mutex> l(mu); inflight--; } cvF.notify_all();
        }
    });
    auto add = [&](Task k) { { std::lock_guard<std::mutex> l(mu); inflight++; q.push_back(std::move(k)); } cvT.notify_one(); };
    try {
        u64 lo = (from - 30ull * G::OV) / G::M * G::M, done = from;
        for (; done < to; lo += G::W - 30ull * G::OV) {
            { std::unique_lock<std::mutex> l(mu); cvF.wait(l, [&] { return inflight < 8 * threads + 64; }); if (!err.empty()) break; }
            gs.window(lo);
            const u64 base = lo + 30ull * G::OV, e = std::min(to, lo + G::W);     // own range is [done, e)
            // head [done, r0) is at least one region long and uses DMAX history, as does the tail after r1
            u32 r0 = (u32)((done - base + RI - 1) / RI) + 1, r1 = (u32)std::min<u64>(G::NREG, (e - base) / RI);
            auto full = [&](u64 a, u64 b, bool head) { // exact engine with the full lead-in
                if (a >= b) return;
                u64 b0 = (a - LEAD) / 30 - lo / 30, b1 = (b + 29) / 30 - lo / 30;
                add({std::make_shared<std::vector<u8>>(gs.fetch(b0, b1 - b0)), 0, head, b0 + lo / 30, nullptr, true, a, b});
            };
            if (r1 <= r0) { full(done, e, false); done = e; continue; }
            std::vector<u16> st; std::vector<u32> h;
            gs.triangles(r0, r1 - r0, st, h);
            full(done, base + r0 * RI, true); full(base + r1 * RI, e, false); done = e;
            auto list = std::make_shared<std::vector<u32>>(); auto data = std::make_shared<std::vector<u8>>();
            {
                std::lock_guard<std::mutex> l(mu);
                for (u32 i = 0; i < 255; i++) { R.gapHist[i] += h[i]; R.primes += h[i]; }
                R.primes += h[255];
                for (u32 i = 0; i < st.size(); i++) {
                    if (st[i] & BAD) throw std::runtime_error("region outside the GPU layout limits");
                    if (st[i] & (WIDE | DEEP) || st[i] > SEND) list->push_back(i); else R.blockDepth[st[i] + 1]++;
                }
            }
            gs.gather(r0, *list, *data);
            for (u64 i = 0; i < list->size(); i += 64) add({data, i, std::min<u64>(64, list->size() - i), base + r0 * RI, list, false, 0, base + r1 * RI});
        }
        { std::unique_lock<std::mutex> l(mu); cvF.wait(l, [&] { return inflight == 0; }); }
    } catch (const std::exception& e) { std::lock_guard<std::mutex> l(mu); err = e.what(); }
    { std::lock_guard<std::mutex> l(mu); end = true; } cvT.notify_all();
    for (auto& t : th) t.join();
    if (!err.empty()) throw std::runtime_error(err);
    for (size_t i = 0; i < redo.size(); i++) { // rare: exact engine with DMAX history on the CPU sieve; may extend itself
        const u64 a = redo[i];
        Result r = runChunk(a, std::min(a + RI, to));
        if (r.tailSettle > LIMIT && a + RI < to) redo.push_back(a + RI);
        deeper(R, r); R.redone++;
    }
    u64 total = 0; for (u64 c : R.gapHist) total += c;
    if (total != R.primes) throw std::runtime_error("CPU and GPU disagree on the number of wide gaps");
    if (R.depth <= SEND + 4 || R.maxGap <= 508) throw std::runtime_error("chunk too small for GPU statistics; use a larger --chunk");
    std::sort(R.events.begin(), R.events.end(), [](auto& x, auto& y) { return x.at < y.at; });
    R.secs = since(t0);
    return R;
}
