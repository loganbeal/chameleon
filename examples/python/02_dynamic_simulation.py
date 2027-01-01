"""Dynamic simulation (IMODE 4): first-order response to a step input."""

import numpy as np

from chameleon import gekko

m = gekko(remote=False)
m.time = np.linspace(0, 10, 51)
u = m.Param(value=np.where(m.time >= 1, 1.0, 0.0))  # step at t = 1
y = m.Var(value=0.0)
m.Equation(5 * y.dt() == -y + 2 * u)  # tau = 5, gain = 2

m.options.IMODE = 4
m.options.NODES = 3
m.solve(disp=False)

exact = 2 * (1 - np.exp(-(10 - 1) / 5))
print(f"y(10) = {y.value[-1]:.4f}  (exact {exact:.4f})")
