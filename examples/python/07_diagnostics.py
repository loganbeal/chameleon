"""Find unsupported features before solving, and inspect a failed solve."""

import chameleon
from chameleon import gekko

# 1. An unsupported feature (remote=True) is reported before any solve.
m = gekko(remote=True)
x = m.Var(value=1)
m.Equation(x**2 == 2)
for d in chameleon.check(m, "solve"):
    print("check:", d["text"], "| feature:", d["feature"])

# 2. A model with no real solution: the solve fails and says why.
m = gekko(remote=False)
z = m.Var(value=1)
m.Equation(z**2 == -1)
m.options.MAX_ITER = 50
try:
    m.solve(disp=False)
except chameleon.SolveError as e:
    print("SolveError:", e)
    print("APPSTATUS =", m.options.APPSTATUS, "| status =", e.result.status)
