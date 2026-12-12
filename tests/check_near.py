"""Independent depth check around a prime: Miller-Rabin primes, plain Python rows.
usage: check_near.py P [columns_before] [columns_after]"""
import sys
def is_prime(n):
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d, s = n-1, 0
    while d % 2 == 0: d//=2; s+=1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):   # deterministic below 3.3e24
        x = pow(a,d,n)
        if x in (1,n-1): continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1: break
        else: return False
    return True
P = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv)>2 else 1800; A = int(sys.argv[3]) if len(sys.argv)>3 else 1500
assert is_prime(P)
left=[]; n=P
while len(left) < B: 
    if is_prime(n): left.append(n)
    n -= 2
right=[]; n=P+2
while len(right) < A:
    if is_prime(n): right.append(n)
    n += 2
pr = left[::-1]+right
print("gap after P:", right[0]-P)
jgap = B            # index in pr of the prime closing the big gap
a = pr[:]; last = lastcol = None
track = []
for k in range(1, B):
    a = [abs(a[i+1]-a[i]) for i in range(len(a)-1)]   # a[i] ends at prime index i+k
    track.append(a[jgap-k])
    for i in range(max(0, jgap-k), len(a)):            # supports ending at or after the gap
        if a[i] > 2: last = (k, a[i], pr[i+k], i+k-jgap)
print("depth of columns at/after the gap:", last[0]+1, " witness value", last[1], "ends at", last[2], "columns after gap", last[3])
print("gap column by order:", [(k+1, track[k]) for k in (0,1,2,3,5,10,20,50,100,200,300,400,600,800) if k < len(track)])
