"""
Run the procedure on every examples/*.loop file and compare with the
'# expect: yes d' / '# expect: no' (and '# expect-int: ...' for --int) lines.
For every answer, also cross-check with the BG17 LP for nested MPhiRFs:
  yes d  -> a nested MPhiRF of depth d exists and none of depth d-1
  no     -> no nested MPhiRF of depth up to NO_CHECK_DEPTH (partial check)

Run with:  python run_tests.py      (inside the Sage environment)
"""

import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlrf_affine import parse_loop, decide, integer_hull_loop, nested_mlrf, NO_CHECK_DEPTH


def expected(text, key):
    m = re.search(r'#\s*%s:\s*(yes\s+\d+|no)' % re.escape(key), text)
    if not m:
        return None
    e = m.group(1).split()
    return (True, int(e[1])) if e[0] == 'yes' else (False, None)


def bg17_check(loop, res):
    if res.has_mlrf:
        if res.depth == 0:
            return True
        ok = nested_mlrf(loop, res.depth) is not None
        if res.depth > 1:
            ok = ok and nested_mlrf(loop, res.depth - 1) is None
        return ok
    return all(nested_mlrf(loop, k) is None for k in range(1, NO_CHECK_DEPTH + 1))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, 'examples', '*.loop')))
    fails = 0
    for f in files:
        text = open(f).read()
        for key, use_int in (('expect', False), ('expect-int', True)):
            exp = expected(text, key)
            if exp is None:
                continue
            loop = parse_loop(text)
            if use_int:
                loop = integer_hull_loop(loop)
            t = time.time()
            res = decide(loop)
            dt = time.time() - t
            got = (res.has_mlrf, res.depth)
            chk = bg17_check(loop, res)
            ok = (got == exp) and chk
            fails += not ok
            ans = ("yes %d" % res.depth) if res.has_mlrf else "no"
            print("%-4s %-28s %-7s got %-7s blow-ups %d  BG17 %-3s  %.2fs"
                  % ("ok" if ok else "FAIL", os.path.basename(f) + (" --int" if use_int else ""),
                     ("yes %d" % exp[1]) if exp[0] else "no", ans, len(res.blowups),
                     "ok" if chk else "BAD", dt))
    print("%d failure(s)" % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
