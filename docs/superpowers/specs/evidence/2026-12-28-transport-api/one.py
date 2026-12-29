import sys, time
from t12 import run
M, C, U, P = "monotone", "colella_sekora", None, "positive"
for s in sys.argv[1:]:
    kw = eval("dict(%s)" % s); t0 = time.time()
    try:
        e, a, b, lo, hi = run(**kw)
        print("%-52s %.4f %.4f %.4f  cy %.2f cz %.2f  min %.4f max %.4f %4.0fs" % (s, e["l1"], e["l2"], e["linf"], a, b, lo, hi, time.time()-t0), flush=True)
    except ValueError as err: print(s, "ValueError", str(err)[:120], flush=True)
