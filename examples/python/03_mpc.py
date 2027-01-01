"""Model predictive control (IMODE 6): drive y to a set point of 40."""

import numpy as np

from chameleon import gekko

m = gekko(remote=False)
m.time = np.linspace(0, 20, 41)

u = m.MV(value=0, lb=0, ub=100)
u.STATUS = 1  # the optimizer may move u
u.DCOST = 0.1  # penalty on each move

y = m.CV(value=0)
y.STATUS = 1  # include the set point in the objective
y.SP = 40
y.TR_INIT = 1  # first-order reference trajectory to the set point...
y.TAU = 2  # ...with time constant 2

m.Equation(5 * y.dt() == -y + 0.8 * u)

m.options.IMODE = 6
m.options.CV_TYPE = 2  # squared error
m.solve(disp=False)

print(f"first move u = {u.value[1]:.3f}, y at the horizon = {y.value[-1]:.3f}")
