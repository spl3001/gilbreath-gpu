// Independent naive check: full rows, plain sieve, no blocks. Usage: brute LIMIT
// Prints pi, twins, max gap, depth by support (all primes < LIMIT) and Odlyzko's G (first pi(LIMIT) entries).
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c, char** v) {
    size_t L = (size_t)atof(v[1]), X = L + 200000; // extra primes so the first pi(L) entries exist in every row
    std::vector<bool> s(X, true); std::vector<int> a; size_t N = 0;
    for (size_t i = 2; i < X; i++) if (s[i]) { a.push_back((int)i); if (i < L) N = a.size(); for (size_t j = i * i; j < X; j += i) s[j] = false; }
    std::vector<int> rowmax; int G = 0, S = 0, twins = 0, gap = 0;
    for (int k = 1;; k++) {
        for (size_t i = 0; i + k < a.size(); i++) a[i] = abs(a[i + 1] - a[i]);
        if (a[0] != 1) { puts("LEFT EDGE BROKEN"); return 1; }
        int ms = 0, mg = 0;
        for (size_t i = 1; i < N; i++) { if (a[i] > mg) mg = a[i]; if (i + k < N) { if (a[i] > ms) ms = a[i]; if (k == 1 && a[i] == 2) twins++; } }
        if (k == 1) gap = ms;
        if (ms > 2) rowmax.push_back(ms);
        if (!S && ms <= 2) S = k;
        if (!G && mg <= 2) G = k;
        if (S && G) break;
    }
    printf("%zu %d %d %d %d", N, twins, gap, S, G);
    long long h = 0; for (int x : rowmax) h = (h * 31 + x) % 1000000007; printf(" rowhash %lld\n", h);
}
