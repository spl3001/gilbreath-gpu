# Verification of Gilbreath's conjecture from 10¹⁶ to 10¹⁷

*Russell Moore* — draft, December 2026

## Abstract

Gilbreath's conjecture states that if one repeatedly takes absolute differences of consecutive terms, starting from the
sequence of primes, every row after the first begins with 1. We check it for all 2,344,318,816,620,308 primes between
10¹⁶ and 10¹⁷. Together with the earlier verification below 10¹⁶, this shows that the conjecture holds for all primes below 10¹⁷.
The largest depth in this range is 1199, at the prime gap of 1184 after 43,841,547,845,541,059. The computation took 93.5 hours
on an NVIDIA RTX 5080. The program, the per-chunk results and an audit script are public, and any part of the range can be
recomputed independently on a CPU in minutes. We also report statistics on how far down the triangle goes before it settles.
Separately, we report depths measured around eight known large prime gaps of 19 to 231 digits, far outside the verified range.
These are local measurements and are not part of the verification.

## 1. The conjecture and earlier work

Let $a_0(i) = p_i$ be the $i$-th prime and $a_{k+1}(i) = |a_k(i+1) - a_k(i)|$. The conjecture is that $a_k(1) = 1$ for all $k \ge 1$.
Proth stated it in 1878 with a flawed proof. Gilbreath rediscovered it in 1958, and Killgrove and Ralston [6] checked it by computer
in 1959. Odlyzko [1] verified it for the first π(10¹³) ≈ 3.4×10¹¹ primes. Plouffe [2] and Colonna [3] independently reached 10¹⁴
in 2025, and Colonna extended this to 1.5×10¹⁵ in March 2026 [3]. Delaveau [4] reported 10¹⁶ in 2026, in a self-published
repository. Chase, Hunter and Tao [5] recently proved the analogous statement for a random model of the primes. The conjecture
itself remains open.

**Depth.** Following Odlyzko, define the depth G(x) as the first order k at which every entry of row k, apart from the leading 1
and over the primes below x, is 0 or 2. Every entry from row 1 on is even except the leading 1. So once a row consists of a 1
followed only by 0s and 2s, every later row has the same form, and the leading 1 never changes again. A computation that reaches
row G(x) therefore verifies the conjecture for the primes below x.

## 2. Method

**Half-gaps.** For $p_j \ge 5$ we store $e_0(j) = (p_j - p_{j-1})/2$, so the settled values 0 and 2 become 0 and 1.
Entry (r+1, j) depends only on (r, j) and (r, j−1). Column j is the set of entries whose support ends at $p_j$.

**Block argument.** A block of columns is evaluated together with D columns of history to its left. Let $r_b \le D$ be the first row
where every entry computed (history included) is 0 or 1. Then the block's own columns stay binary through row D. Below row D,
a non-binary value can only enter through the column just left of the block, so it is enough that the previous block has settled
by row D. The program chooses D at least as large as the settle row of the previous block, and retries with a larger D if needed.
At the start of a chunk D = 8192, so chunks join exactly provided every depth is below 8192 − 72 = 8120. The audit checks this.
The same condition is the only thing this run needs from the primes below 10¹⁶; there the depth is 969 [4].

**CPU engine.** A segmented wheel sieve (mod 30 and 210) and blocks of 16,384 columns, evaluated with AVX-512, AVX2 or NEON.

**GPU engine.** The range is cut into chunks of 10¹³. On the GPU, each chunk is sieved with a residue-class sieve modulo 30030,
transposed, and cleared of remaining semiprimes. Triangles are then computed on regions of 8192 bytes (about 6,555 primes), with
enough lead-in to cover the previous region's depth. A region that has not settled within the rows the GPU evaluates is passed to
the CPU engine. If a region settles late in its last columns, the next region is recomputed with more history. The program
communicates with the NVIDIA driver directly and uses no CUDA libraries.

**Interruption during the run.** At 38.5% the program stopped, as designed, on a case it had assumed impossible: two adjacent
regions both settling late (rows 512 and 598), caused by two separate deep spots. The handling was extended to chain such regions.
The affected chunk, 4.467×10¹⁶ to 4.468×10¹⁶, was recomputed on the GPU and, separately, in full on the CPU. Every field agreed:
260,836,433,081 primes, depth 812, largest gap 918, all 699 row maxima, and every deep block. The run then completed.

## 3. Checks

1. **Prime count.** The chunks contain 2,344,318,816,620,308 primes, equal to π(10¹⁷) − π(10¹⁶).
2. **Twin primes.** The run found 80,644,643,655,861 gaps of 2, equal to π₂(10¹⁷) − π₂(10¹⁶) (OEIS A007508).
3. **First occurrences.** Each of the 83 gap sizes whose first occurrence (from the public list of prime gaps) lies in the range
   appears first in the chunk that contains it.
4. **CPU recomputation.** The chunk containing the largest depth (4.384×10¹⁶ to 4.385×10¹⁶) and the chunk where the run stopped
   were recomputed with the CPU engine, which is independent of the GPU kernels. All exact fields agree.
5. **Low range.** A CPU run from 0 to 10¹³ gives π(10¹³) and Odlyzko's G(10¹³) = 635.
6. **Simple implementations.** A brute-force program (full rows, no blocks) and a plain Python implementation with Miller–Rabin
   primality agree with the engines on small ranges and around individual primes.

A chunk of 10¹³ takes about 8 minutes on an 8-core desktop CPU. Instructions for recomputing a chunk are in the README.

## 4. Results

| | |
|---|---|
| Range | 10¹⁶ to 10¹⁷, 9,000 chunks |
| Primes | 2,344,318,816,620,308 |
| Largest depth | 1199, ending at 43,841,547,845,547,653, from the gap of 1184 after 43,841,547,845,541,059 |
| Next largest | 1122 (gap 1174, not a record gap), 1103, 1102 (gap 1058), 1077, 1073 (three times) |
| Largest gap | 1220 after 80,873,624,627,234,849; depth there 1073 |
| Places with depth ≥ 1000 / ≥ 800 | 36 / 8,342 |
| Largest ratio of depth to gap | 805 / 708 |
| Hardware | NVIDIA RTX 5080, AMD Ryzen 7 9800X3D; 93.5 hours of chunk time |

**Record progression.** New depth records in order (records inside a single chunk are not listed): 782, 861, 909, 915, 949, 973,
1073 (at the gap of 1120 after 19,182,559,946,240,569), 1103, 1199.

**Decay of large gaps.** The largest entry in row k anywhere in the range, for selected k:

| k | 1 | 10 | 100 | 200 | 300 | 400 | 500 | 600 | 800 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| largest entry | 1220 | 1142 | 1058 | 956 | 852 | 750 | 662 | 572 | 366 | 172 |

After the first few rows the largest entry falls by about one per row. Next to a large gap the entries are 0 and 2 about equally
often, so each row takes about 1 off the large value. Large and small entries combine under |a − b| the way odd and even numbers
do, as in Pascal's triangle mod 2, so the region below a large gap forms a Sierpinski pattern (see `figures/plots.html`). At the
largest gap of each chunk the depth is typically about 80% of the gap, ranging from 29% to 102%.

**Settling of blocks.** Over all blocks of about 6,555 primes, half settle by row 197, 99% by row 349, and 99.99% by row 509.
The fraction of blocks not yet settled falls by about a factor of ten every 80 rows.

**Other statistics.** The smallest gap size that does not occur below 10¹⁷ is 1094 (it first occurs at 139,033,656,446,725,643).
Gaps of 2 outnumber gaps of 4 by 11,396,823 in the range.

## 5. Depths at single large gaps (outside the verified range)

The triangle can also be computed around one known large gap, using enough consecutive primes on both sides of it. This gives the
depth at that place only. It verifies nothing about the primes in between, and the gaps below are all far beyond 10¹⁷, so these
values have no bearing on the verification above. Colonna [3] reported 1347, 1559 and 1935 in this way. We reproduce those and
measure five more gaps from the public list of prime gaps:

| Prime before the gap | Digits | Gap | Depth |
|---|---|---|---|
| 5733241593241196731 | 19 | 1488 | 1347 |
| 20733746510561442863 | 20 | 1676 | 1559 |
| 6021312001028259683626568699 | 28 | 1994 | 1935 |
| 100000000000000335961257263967457 | 33 | 2554 | 2285 |
| 66586861931 × 151# / 2310 − 400 | 67 | 5290 | 3276 |
| 7910896513 × 283# / 30 − 6480 | 127 | 10716 | 8294 |
| 6213645659191 × 337# / 210 − 7908 | 146 | 14282 | 11927 |
| 36418480512973 × 541# / 210 − 7610 | 231 | 20432 | 10233 |

The primes are strong probable primes to bases 2, 3, 5 and 7, and every number between consecutive primes is proven composite.
Each window is wide enough that the depth found lies inside it, and the program checks this. The gap of 20,432 is the largest of
the eight but gives a smaller depth than the gap of 14,282, so the depth depends on the gaps around a large gap as well as on its size.

## 6. Reproducibility and data

The repository contains the source code, precompiled GPU kernels, one JSON line per chunk (prime count, depth and its location,
largest gap, gap histogram, largest entry per row, histogram of block depths, every block of depth ≥ 800), the audit script and
the comparison script. Any chunk can be recomputed with one command and compared field by field.

**Use of AI.** The software and this draft were written with the help of an AI assistant (Claude, Anthropic). The author directed
the work, ran the computations, checked the results, and is responsible for the content.

## References

1. A. M. Odlyzko, *Iterated absolute values of differences of consecutive primes*, Math. Comp. 61 (1993), 373–380.
2. S. Plouffe, *Verification of Gilbraith's conjecture up to 10^14* (title as published), arXiv:2510.06688 (2025).
3. J.-F. Colonna, *Proth-Gilbreath Conjecture*, https://www.lactamme.polytechnique.fr/descripteurs/GilbreathConjecture.01.Ang.html (2025–2026).
4. L. Delaveau, *gilbreath-cpu*, https://github.com/lilian-miakito/gilbreath-cpu (2026).
5. Chase, Hunter, Tao, *Gilbreath's conjecture: a Cramér random model and a deterministic analysis*, arXiv:2607.08712 (2026).
6. R. B. Killgrove, K. E. Ralston, *On a conjecture concerning the primes*, Math. Tables Aids Comput. 13 (1959), 121–122.
7. OEIS A007508, *Number of twin prime pairs below 10^n*.
