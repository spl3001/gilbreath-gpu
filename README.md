# Gilbreath's conjecture from 10^16 to 10^17

Gilbreath's conjecture (Proth 1878, Gilbreath 1958): starting from the sequence of primes, repeatedly replace the sequence by the
absolute differences of consecutive terms. Every row after the first begins with 1.

    2   3   5   7  11  13  17  19  23  29
      1   2   2   4   2   4   2   4   6
        1   0   2   2   2   2   2   2
          1   2   0   0   0   0   0
            1   2   0   0   0   0
              1   2   0   0   0

This repository contains a verification of the conjecture for all 2,344,318,816,620,308 primes between 10^16 and 10^17. The
computation took 93.5 hours on an NVIDIA RTX 5080 graphics card. The repository includes:

- the program (C++ and CUDA; builds with g++, runs with a recent NVIDIA driver),
- the results for each of the 9,000 chunks,
- an audit script that checks the results against known prime counts,
- a draft write-up: [WRITEUP.md](WRITEUP.md).

## Results

| | 10^16 to 10^17 |
|---|---|
| Primes | 2,344,318,816,620,308, equal to π(10^17) − π(10^16) |
| Twin-prime pairs | 80,644,643,655,861, equal to π₂(10^17) − π₂(10^16) (OEIS A007508) |
| First occurrences of gap sizes | all 83 in this range (public prime gap list) occur in the expected chunk |
| Largest depth | 1199, ending at 43,841,547,845,547,653 (gap of 1184 after 43,841,547,845,541,059) |
| Largest prime gap | 1220 after 80,873,624,627,234,849 (depth 1073) |
| Places with depth ≥ 1000 / ≥ 800 | 36 / 8,342 |
| Row by which a block (≈6,555 primes) settles | 197 (median), 349 (99%), 509 (99.99%) |

The depth is the first row from which every entry except the leading 1 is 0 or 2 (Odlyzko's convention). After that row the
leading 1 cannot change, so a finite computation verifies the conjecture for a finite range.

The repository also contains a CPU run from 0 to 10^13 (`results/to_1e13.jsonl`), which gives Odlyzko's 1993 depth of 635.

### Scope

The run covers 10^16 to 10^17. Extending the conclusion to all primes below 10^17 requires that the conjecture holds below
10^16 with depth below 8120. Earlier results:

| Range | Source | Depth | Form |
|---|---|---|---|
| below 10^13 | Odlyzko (1993); also rerun here | 635 | journal article |
| below 10^14 | Plouffe; Colonna (2025) | 693 | arXiv:2510.06688 |
| below 1.5×10^15 | Colonna (2026) | 811 | author's web page |
| below 10^16 | Delaveau (2026) | 969 (near 1.69×10^15) | author's GitHub repository |

### Depths at single gaps

The triangle can also be computed around a single known large prime gap. This gives the depth at that place only and verifies
nothing about the primes in between. The gaps measured this way lie far beyond 10^17 and are not part of the verification above. `tests/deep_spot.py` does this for primes of any size. It reproduces Colonna's values of
1347, 1559 and 1935. The largest value measured here:

| Prime before the gap | Gap | Depth |
|---|---|---|
| 6213645659191 × 337# / 210 − 7908 (146 digits) | 14,282 | 11,927 |

The primes on either side of this gap are strong probable primes to bases 2, 3, 5 and 7; the numbers between them are proven
composite. Other values are listed in [WRITEUP.md](WRITEUP.md).

## Build

Windows (MinGW-w64 GCC; the `-Wa` flag works around a MinGW stack-alignment bug):

    g++ -O3 -march=native -std=c++20 -static -Wa,-muse-unaligned-vector-move src/gilbreath.cpp -o build/gilbreath.exe

Linux: `g++ -O3 -march=native -std=c++20 -pthread src/gilbreath.cpp -o build/gilbreath`
macOS: `clang++ -O3 -mcpu=native -std=c++20 src/gilbreath.cpp -o build/gilbreath`

The CPU engine has no other dependencies. The GPU engine loads the included `build/sieve.ptx`. It communicates with the NVIDIA
driver directly; no CUDA toolkit needed. Rebuilding the kernels from `src/sieve.cu` with `python build_kernels.py` requires the
CUDA toolkit's NVRTC (set `CUDA_PATH` if it is not in the default location). Turing (RTX 20xx) or newer.

## Verify These Results

1. Audit the result files (Python 3, a few minutes each):

       python merge.py results/from_1e16/pc.jsonl.gz
       python merge.py results/to_1e13.jsonl

   This checks that the chunks are contiguous and that their prime counts sum to the known values, and prints the records.
   The two files cover ranges that do not meet, so audit them separately.

2. Rerun a chunk on the CPU and compare it with the GPU result, for example the chunk containing the depth of 1199:

       build/gilbreath run --from 43840000000000000 --to 43850000000000000 --chunk 1e11 --threads 16 --out mine.jsonl
       python tests/compare.py mine.jsonl results/from_1e16/pc.jsonl.gz

   The CPU engine runs one chunk per thread, so the 10^13 chunk is split into 100 chunks of 10^11. `compare.py` combines them
   before comparing. The CPU engine is independent of the GPU engine and its kernels. `compare.py` requires the prime count,
   last prime, depth and its location, largest gap, gap histogram, blocks of depth ≥ 800, and the exactly computed row maxima to
   match. On a Ryzen 7 9800X3D (8 cores, 16 threads) one 10^13 chunk takes about 8 minutes.

   Two chunks have been rerun this way, and both match: the chunk above (455 s) and 44,670,000,000,000,000 to
   44,680,000,000,000,000. Independent reruns of other chunks would strengthen the result; reports can be filed as issues.

3. `tests/brute.cpp` (plain sieve and full rows) and `tests/check_near.py` (Miller–Rabin and plain Python rows) are simple
   independent implementations for small ranges and for the neighborhood of one prime:

       build/gilbreath near 43841547845541059
       python tests/check_near.py 43841547845541059

## Files

| Path | Contents |
|---|---|
| `src/gilbreath.cpp` | CPU engine (segmented wheel sieve, block triangles with AVX-512/AVX2/NEON), command line, block argument |
| `src/gpu.h`, `src/sieve.cu` | GPU pipeline: class sieve, transpose, semiprime clearing, triangles on 8192-byte regions; flagged regions go to the CPU engine |
| `build/sieve.ptx` | compiled kernels (PTX 8.0) |
| `merge.py` | combines result files and audits them against π(x) |
| `tests/` | `compare.py` (CPU vs GPU), `brute.cpp`, `check_near.py`, `deep_spot.py` (depth at a known gap of any size) |
| `results/from_1e16/pc.jsonl.gz` | one JSON line per 10^13 chunk, 9,000 chunks |
| `results/to_1e13.jsonl` | CPU run from 0 to 10^13, 100 chunks |
| `results/spots.json` | depths at the largest gap of each chunk and at record gaps (cache for `plots.py`) |
| `plots.py`, `plots_template.html`, `figures/plots.html` | charts: deep spots, depth vs gap, depth vs size, histograms |
| `tools/triangle20.py`, `tools/triangle_dots.py` | small triangles for illustration (`figures/*.png`) |

Each result line holds `from`, `to`, `primes`, `last_prime`; `depth`, `depth_value` (the last entry above 2) and `depth_at`
(the prime where it occurs); `max_gap`, `max_gap_at`; `row_max` (largest entry in each row; GPU values are exact above 508 and
from row 400 on); `gap_hist`; `block_depth` (histogram of block depths); `events` (`[depth, prime, largest gap]` for each block
of depth ≥ 800); and `secs`.

SHA-256 checksums are in `SHA256SUMS`.

## Joining chunks

Each block of columns is computed together with enough columns of history to cover the depth of the block before it. At the
start of a chunk the program uses 8192 columns of history, its maximum, and `merge.py` rejects any depth of 8120 or more. With
that condition, separate chunks and ranges join exactly. A run starting at 0 also checks directly that the first 8192 rows start
with 1. See the comment at the top of `src/gilbreath.cpp` and [WRITEUP.md](WRITEUP.md).

## Thanks

Thanks to [Jean-François Colonna](https://www.lactamme.polytechnique.fr/descripteurs/GilbreathConjecture.01.Ang.html), who
keeps the record of verifications and put this project in touch with Lilian Delaveau, and to
[Lilian Delaveau](https://github.com/lilian-miakito), whose verification to 10^16 the 10^17 run builds on, and for
discussions of methods and results.

## License

MIT, see `LICENSE`. The software was written with the help of an AI coding assistant (Claude, by Anthropic). The author
checked the results and is responsible for them.
