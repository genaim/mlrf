"""
Randomized cross-check of the decision procedure against the BG17 LP for
nested MPhiRFs (an independent method):
  yes d  -> a nested MPhiRF of depth d exists, and none of depth d-1
  no     -> no nested MPhiRF of any depth up to BOUND

U is drawn either at random or as V D V^{-1} with a random diagonal D, so
that eigen-pairs (and blow-ups) are frequent.

Usage (inside the Sage environment):
    python random_check.py [count] [seed] [options]

Options:
    --vars N | A-B    number of variables, fixed or a range (default 1-3)
    --cons N | A-B    number of guard constraints (default 1-3)
    --coef C          coefficients of B, b and U are drawn from [-C, C] (default 3)
    --diag P          probability that U is drawn as V D V^{-1} (default 0.55)
    --bound D         for "no" answers, check depths up to D (default 6)
    --timeout T       give up on a loop after T seconds (default 60, 0 = no limit)
    --no-check        skip the BG17 cross-check (only run the procedure)
    -v                print every loop with its answer and time
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sage.all import QQ, matrix, vector, identity_matrix
from mlrf_affine import Loop, decide, nested_mlrf
from cysignals.alarm import alarm, cancel_alarm, AlarmInterrupt

def parse_range(text):
    """'3' -> (3, 3), '2-5' -> (2, 5)."""
    if '-' in text:
        a, b = text.split('-', 1)
        lo, hi = int(a), int(b)
    else:
        lo = hi = int(text)
    if lo < 1 or hi < lo:
        raise argparse.ArgumentTypeError("bad range: %s" % text)
    return lo, hi


def rand_loop(rng, vars_range=(1, 3), cons_range=(1, 3), coef=3, p_diag=0.55):
    n = rng.randint(*vars_range)
    m = rng.randint(*cons_range)
    small = max(1, (2 * coef) // 3)
    B = matrix(QQ, m, n, [rng.randint(-coef, coef) for _ in range(m * n)])
    b = vector(QQ, [rng.randint(-coef, coef) for _ in range(m)])
    if rng.random() >= p_diag:
        U = matrix(QQ, n, n, [rng.randint(-coef, coef) for _ in range(n * n)])
    else:
        while True:
            V = matrix(QQ, n, n, [rng.randint(-small, small) for _ in range(n * n)])
            if V.det() != 0:
                break
        D = matrix.diagonal(QQ, [rng.choice([-1, 0, 1, 1, 2, 3, QQ(1) / 2]) for _ in range(n)])
        U = V * D * V.inverse()
    c = vector(QQ, [rng.randint(-small, small) for _ in range(n)])
    return Loop(B, b, U, c, QQ)


def main():
    ap = argparse.ArgumentParser(description="Randomized cross-check against the BG17 LP.")
    ap.add_argument('count', nargs='?', type=int, default=300)
    ap.add_argument('seed', nargs='?', type=int, default=1)
    ap.add_argument('--vars', type=parse_range, default=(1, 3))
    ap.add_argument('--cons', type=parse_range, default=(1, 3))
    ap.add_argument('--coef', type=int, default=3)
    ap.add_argument('--diag', type=float, default=0.55)
    ap.add_argument('--bound', type=int, default=6)   # arbitrary, no finite bound is complete
    ap.add_argument('--timeout', type=float, default=60)
    ap.add_argument('--no-check', action='store_true')
    ap.add_argument('-v', action='store_true')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    stats = {'yes': 0, 'no': 0, 'blowup': 0, 'irr': 0, 'error': 0, 'timeout': 0}
    bad = 0
    t_decide = 0.0
    t_max = 0.0
    max_depth = 0
    t0 = time.time()
    for it in range(args.count):
        L = rand_loop(rng, args.vars, args.cons, args.coef, args.diag)
        t1 = time.time()
        try:
            if args.timeout > 0:
                alarm(args.timeout)
            try:
                res = decide(L)
            finally:
                cancel_alarm()
        except AlarmInterrupt:
            stats['timeout'] += 1
            print("TIMEOUT at #%d (n=%d, more than %gs)" % (it, L.n, args.timeout))
            continue
        except Exception as e:
            stats['error'] += 1
            print("ERROR at #%d (%s: %s)\n%s" % (it, type(e).__name__, str(e)[:200], L))
            continue
        dt = time.time() - t1
        t_decide += dt
        t_max = max(t_max, dt)
        if res.blowups:
            stats['blowup'] += 1
            if any(mu not in QQ for mu, _, _ in res.blowups):
                stats['irr'] += 1
        if res.has_mlrf:
            stats['yes'] += 1
            max_depth = max(max_depth, res.depth)
        else:
            stats['no'] += 1
        if args.v:
            print("#%d n=%d: %s%s, %d blow-up(s), %.3fs" % (
                it, L.n, "yes" if res.has_mlrf else "no",
                " %d" % res.depth if res.has_mlrf else "", len(res.blowups), dt))
        if args.no_check:
            continue
        if res.has_mlrf:
            ok = res.depth == 0 or (nested_mlrf(L, res.depth) is not None and
                                    (res.depth == 1 or nested_mlrf(L, res.depth - 1) is None))
        else:
            ok = all(nested_mlrf(L, d) is None
                     for d in range(1, args.bound + 1))
        if not ok:
            bad += 1
            print("MISMATCH at #%d: answer %s depth %s\n%s" % (it, res.has_mlrf, res.depth, L))
    print("%d loops (seed %d, vars %d-%d, cons %d-%d, coef %d): %d yes (max depth %d), %d no, "
          "%d with blow-ups (%d irrational)" % (
              args.count, args.seed, args.vars[0], args.vars[1], args.cons[0], args.cons[1],
              args.coef, stats['yes'], max_depth, stats['no'], stats['blowup'], stats['irr']))
    print("procedure: %.2fs total, %.3fs average, %.3fs max per loop" % (
        t_decide, t_decide / max(1, args.count), t_max))
    if stats['timeout']:
        print("%d loop(s) skipped after the time limit of %gs" % (stats['timeout'], args.timeout))
    if stats['error']:
        print("%d loop(s) could not be handled (see ERROR above)" % stats['error'])
    if args.no_check:
        print("cross-check skipped, %.1fs total" % (time.time() - t0))
    else:
        print("%d mismatches, %.1fs total (including the cross-check)" % (bad, time.time() - t0))
    return 1 if bad or stats['error'] else 0


if __name__ == '__main__':
    sys.exit(main())
