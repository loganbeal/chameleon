"""Parameter estimation (IMODE 2): fit y = a * exp(b * x) to data."""

import numpy as np

from chameleon import gekko

xm = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ym = 1.5 * np.exp(0.8 * xm)  # data generated with a = 1.5, b = 0.8

m = gekko(remote=False)
x = m.Param(value=xm)
a = m.FV(value=1.0)
b = m.FV(value=0.5)
a.STATUS = 1  # estimate a
b.STATUS = 1  # estimate b
y = m.CV(value=ym)
y.FSTATUS = 1  # use the measurements
m.Equation(y == a * m.exp(b * x))

m.options.IMODE = 2
m.options.EV_TYPE = 2  # squared error
m.solve(disp=False)

print(f"a = {a.value[0]:.4f}, b = {b.value[0]:.4f}")
