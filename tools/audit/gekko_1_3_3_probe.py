"""Phase 0 audit probe for GEKKO 1.3.3.

Builds small GEKKO models WITHOUT solving and prints the in-memory model
representation (entity lists, expression strings, connections, objects),
then probes the SOLVER_EXTENSION dispatch. Any attempt to spawn a process
is intercepted and reported.

Usage (in an isolated venv):
    pip install gekko==1.3.3 numpy
    python -I tools/audit/gekko_1_3_3_probe.py > docs/compatibility/audit/gekko-1.3.3-probe-output.txt

Development-only tool. Not part of the product.
"""
import os, subprocess, numpy as np
# guard: fail loudly if anything tries to spawn a process
_orig = subprocess.Popen
class Boom(Exception): pass
def guard(*a, **k): raise Boom("subprocess attempted: %r" % (a,))
subprocess.Popen = guard
from gekko import GEKKO

def dump(m, title):
    print("=== ", title)
    print(" constants:", [(c.name, c.value) for c in m._constants])
    print(" params:", [(p.name, p.type, str(p.value), p.LOWER, p.UPPER) for p in m._parameters])
    print(" vars:", [(v.name, v.type, str(v.value), v.LOWER, v.UPPER) for v in m._variables])
    print(" inters:", list(zip([i.name for i in m._intermediates], m._inter_equations)))
    print(" eqs:", [e.value for e in m._equations])
    print(" objs:", m._objectives)
    print(" conns:", m._connections)
    print(" objects:", m._objects)
    print(" time:", m.time)
    print(" path files:", sorted(os.listdir(m._path)))

m = GEKKO(remote=False)
x = m.Var(value=2.0); y = m.Var(value=3.0)
m.Equation(x**2 + y == 7)
dump(m, "acceptance test")

m = GEKKO(remote=False)
x = m.Var(1, lb=0, ub=10, name='x'); y = m.Var(2)
c = m.Const(3.5, name='k'); p = m.Param(-2.0)
z = m.Intermediate(x*y - p)
m.Equation(x + y == 5); m.Equation(x - -2 >= y*1e-6)
m.Equations([z <= 4, m.exp(x) - m.log(y) < m.sqrt(c)])
m.Minimize((x-3)**2 + (y-2)**2); m.Maximize(-z); m.Obj(m.sigmoid(x)+m.acosh(y)+abs(x)+2**x - x/3)
m.Equation(-x == m.tanh(y)*np.float64(2.5))
dump(m, "static mix")

m = GEKKO(remote=False)
m.time = np.linspace(0, 1, 6)
k = m.FV(0.5); k.STATUS = 1
u = m.MV(value=0, lb=-1, ub=1); u.STATUS=1; u.DCOST=0.1
xs = m.SV(1.0); yc = m.CV(0.0); yc.STATUS=1; yc.SP=1.0
m.Equation(xs.dt() == -k*xs + u)
m.Equation(yc == 2*xs)
m.fix_final(xs, 0.2); m.free_initial(yc)
s = m.sum([xs, u, xs*2]); a2 = m.abs2(u)
m.pwl(xs, m.Var(), [0,1,2],[0,1,4])
m.options.IMODE = 6
dump(m, "dynamic mpc")
print(" FV opts:", {o: k.__dict__.get(o) for o in ['STATUS','DMAX','LSTVAL','NEWVAL']})
print(" CV opts:", {o: yc.__dict__.get(o) for o in ['STATUS','SP','TR_INIT','FDELAY']})

# solver extension dispatch probe
m = GEKKO(remote=False)
x = m.Var(1); m.Equation(x == 2)
m.options.SOLVER_EXTENSION = "RUST"
try: m.solve(disp=False)
except Exception as e: print("RUST + default SOLVER ->", type(e).__name__, e)
m.options.SOLVER = "rust"
try: m.solve(disp=False)
except Exception as e: print("RUST + string SOLVER ->", type(e).__name__, e)
m.options.SOLVER_EXTENSION = 0; m.options.SOLVER = 3
try: m.solve(disp=False)
except Boom as e: print("default path ->", e, "| files:", sorted(os.listdir(m._path)))
print("hashable?", end=" ")
try: hash(x); print("yes")
except TypeError as e: print("no:", e)
m2 = GEKKO(remote=False); i1 = m2.Intermediate(x+1)
print("intermediate name in 2nd model:", i1.name, "| model names:", m._model_name, m2._model_name)
print("chained compare:", end=" ")
try: print(str(1 < x < 3))
except Exception as e: print(type(e).__name__, e)
print("numpy arr * var:", type(np.array([1.0,2.0])*x))
print("var value types:", type(x.value), type(x.VALUE), x.value.change)

# ---- part 2: object strings and data files ----
print("=== objects probe")
m = GEKKO(remote=False)
x = m.Var(); y = m.Var()
m.cspline(x, y, np.array([0.,1,2]), np.array([0.,1,4]))
xx = m.axb(np.eye(2), [1,2])
q = m.qobj([1,2], A=np.eye(2))
X,Y,U = m.state_space(np.eye(2), np.ones((2,1)), np.ones((1,2)))
yy,uu = m.arx({'a':np.array([[0.5]]),'b':np.array([[[1.0]]]),'c':np.array([0.0])})
z = m.Var(); m.bspline(x, y, z, np.array([0.,1,2,3]), np.array([0.,1,2,3]), np.ones((4,4)), data=True)
m.periodic(x); v = m.vsum(x); m2 = m.max2(x,y); s = m.sign2(x)
print("objects:", m._objects)
print("conns:", m._connections)
print("files:", sorted(os.listdir(m._path)))
