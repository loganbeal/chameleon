"""GEKKO spline objects through ``m.solve()`` in Rust: ``m.cspline``, ``m.pwl`` and ``m.bspline``
(knots and gridded data).

Semantics: docs/numerical/object-data.md (contracts A-29, A-30, A-32; ADR-0015). Expected values
come from SciPy (``CubicSpline(bc_type="natural")``, FITPACK ``bisplev``, ``RectBivariateSpline``),
``numpy.interp``, and closed forms. Every test runs under ``isolated_solve``.
"""

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

interpolate = pytest.importorskip("scipy.interpolate")


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def test_cspline_imode2_matches_scipy(isolated_solve, ext):
    # gekko_examples.ipynb: a natural cubic spline evaluated at 50 points in [-1, 6], including
    # outside the data (A-29: natural end conditions, end pieces continued).
    xm = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    ym = [0.1, 0.2, 0.3, 0.5, 1.0, 0.9]
    xs = list(np.linspace(-1.0, 6.0, 50))
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=xs)
    y = m.Var()
    m.cspline(x, y, xm, ym)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    scipy_y = interpolate.CubicSpline(xm, ym, bc_type="natural")(xs)
    assert list(y.value) == pytest.approx(list(scipy_y), abs=1e-9)
    isolated_solve.assert_clean(m)


def test_cspline_unequal_spacing_matches_scipy_natural(isolated_solve, ext):
    # A-29: natural cubic spline (C² continuous) on unequally spaced knots matches SciPy.
    xm = [0.0, 0.5, 2.0, 2.3, 4.0, 7.0]
    ym = [-0.5, 0.3, 0.7, 2.0, 1.0, -1.0]
    xs = list(np.linspace(-1.0, 8.0, 40))
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=xs)
    y = m.Var()
    m.cspline(x, y, xm, ym)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    natural = interpolate.CubicSpline(xm, ym, bc_type="natural")(xs)
    assert list(y.value) == pytest.approx(list(natural), abs=1e-9)
    isolated_solve.assert_clean(m)


def test_cspline_corpus_example_reaches_natural_minimum(isolated_solve, ext):
    # examples/test_cspline.py (numpy seed 0, random data) with natural cubic spline.
    rng = np.random.RandomState(0)
    xd = rng.rand(50) * 10 + 10
    yd = 3 * np.sin(xd) - (xd - 3)
    x0 = rng.rand(1) * 10 + 10
    m = GEKKO(remote=False)
    x = m.Var(value=x0)
    y = m.Var()
    m.cspline(x, y, xd, yd, True)
    m.Obj(y)
    m.options.IMODE = 3
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    order = np.argsort(xd)
    cs = interpolate.CubicSpline(xd[order], yd[order], bc_type="natural")
    assert y.value[0] == pytest.approx(float(cs(x.value[0])), abs=1e-6)
    assert abs(float(cs(x.value[0], 1))) < 1e-4
    isolated_solve.assert_clean(m)


def test_cspline_minimum_of_a_spline(isolated_solve, ext):
    # test_cspline.py with fixed data: minimize y = S(x) over the data range (bound_x=True).
    # At the optimum S'(x) = 0 and y = S(x) (SciPy's spline as the independent reference).
    xd = np.linspace(10, 20, 40)
    yd = 3 * np.sin(xd) - (xd - 3)
    s = interpolate.CubicSpline(xd, yd, bc_type="natural")
    m = GEKKO(remote=False)
    x = m.Var(value=17.0)
    y = m.Var()
    m.cspline(x, y, xd, yd, True)
    m.Minimize(y)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    xs = x.value[0]
    assert m.options.APPSTATUS == 1
    assert y.value[0] == pytest.approx(float(s(xs)), abs=1e-8)
    assert abs(float(s(xs, 1))) < 1e-6
    # The global minimum on [10, 20] (a dense scan of the same spline).
    grid = np.linspace(10, 20, 200001)
    assert y.value[0] <= float(s(grid).min()) + 1e-8
    isolated_solve.assert_clean(m)


def test_cspline_linear_data_is_exact_outside(isolated_solve, ext):
    # Closed form: the natural spline of linear data is that line everywhere.
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=[-5.0, 0.5, 3.3, 12.0])
    y = m.Var()
    m.cspline(x, y, [0, 1, 4, 6], [1, 3, 9, 13])
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert list(y.value) == pytest.approx([2 * v + 1 for v in x.value], abs=1e-10)
    isolated_solve.assert_clean(m)


def test_bspline_knots_imode2_matches_fitpack(isolated_solve, ext):
    # test_bspline.py's first spline (z = x y on [-1, 1]^2) at points inside and outside;
    # A-30: FITPACK coefficients, arguments clamped to the knot span.
    tx = [-1, -1, -1, -1, 1, 1, 1, 1]
    c = [
        1.0,
        0.33333333,
        -0.33333333,
        -1.0,
        0.33333333,
        0.11111111,
        -0.11111111,
        -0.33333333,
        -0.33333333,
        -0.11111111,
        0.11111111,
        0.33333333,
        -1.0,
        -0.33333333,
        0.33333333,
        1.0,
    ]
    xs = list(np.linspace(-1.5, 1.5, 25))
    ys = list(np.linspace(-1.2, 1.4, 25))
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(xs)
    y = m.Param(ys)
    z = m.Var()
    m.bspline(x, y, z, tx, tx, c, data=False)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    fitpack = [float(interpolate.bisplev(a, b, (tx, tx, c, 3, 3))) for a, b in zip(xs, ys)]
    assert list(z.value) == pytest.approx(fitpack, abs=1e-9)
    isolated_solve.assert_clean(m)


def test_bspline_knots_minimum_is_a_corner(isolated_solve, ext):
    # test_bspline.py's first model: minimize z over [-10, 10]^2. The surface is x y on
    # [-1, 1]^2 and constant outside, so the minimum is -1.
    tx = [-1, -1, -1, -1, 1, 1, 1, 1]
    ctrl = [-1.0, -1 / 3, 1 / 3, 1.0]
    c = [a * b for a in ctrl for b in ctrl]
    m = GEKKO(remote=False)
    x = m.Var(0.5, -10, 10)
    y = m.Var(0.5, -10, 10)
    z = m.Var(2)
    m.bspline(x, y, z, tx, tx, c, data=False)
    m.Obj(z)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert z.value[0] == pytest.approx(-1.0, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(-1.0, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_bspline_data_too_few_points_is_rejected_before_solving(isolated_solve, ext):
    # A cubic needs at least 4 data points per direction (A-40).
    m = GEKKO(remote=False)
    g = np.linspace(-1, 1, 3)
    x = m.Var(0.5, -1, 1)
    y = m.Var(0.5, -1, 1)
    z = m.Var()
    m.bspline(x, y, z, g, g, np.outer(g, g))
    m.Obj(z)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    d = ei.value.diagnostics
    assert any("more than 3 data points" in x["message"] for x in d)
    isolated_solve.assert_clean(m)


PWL_X = [1, 2, 3, 3.5, 4, 5]
PWL_Y = [1, 0, 2, 2.5, 2.8, 3]


def _pwl_line(x):
    # numpy.interp inside the data, the end segments continued outside (A-32).
    xp, yp = np.array(PWL_X, float), np.array(PWL_Y, float)
    x = np.asarray(x, float)
    lo = yp[0] + (x - xp[0]) * (yp[1] - yp[0]) / (xp[1] - xp[0])
    hi = yp[-1] + (x - xp[-1]) * (yp[-1] - yp[-2]) / (xp[-1] - xp[-2])
    return np.where(x < xp[0], lo, np.where(x > xp[-1], hi, np.interp(x, xp, yp)))


def test_pwl_imode2_matches_piecewise_linear_values(isolated_solve, ext):
    # 25 points in [0, 6], inside and outside the data (A-32).
    xs = list(np.linspace(0.0, 6.0, 25))
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=xs)
    y = m.Var()
    m.pwl(x, y, PWL_X, PWL_Y)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert list(y.value) == pytest.approx(list(_pwl_line(xs)), abs=1e-9)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-12)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("x0", [4.5, 1.5, 0.0, 2.0, 7.0])
def test_pwl_fixed_input(isolated_solve, ext, x0):
    # Values at fixed x (GEKKO: 2.9, 0.5, 2.0 at 4.5, 1.5, 0), a break point and beyond the
    # data on the right.
    m = GEKKO(remote=False)
    x = m.FV(value=x0)
    y = m.Var()
    m.pwl(x, y, PWL_X, PWL_Y)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert y.value[0] == pytest.approx(float(_pwl_line(x0)), abs=1e-9)
    isolated_solve.assert_clean(m)


def test_pwl_unsorted_data_and_inverse(isolated_solve, ext):
    # GEKKO sorts the data by x; solving y = L(x) for x on a monotone segment (closed form:
    # L(x) = 2.65 on [3.5, 4] at x = 3.75).
    m = GEKKO(remote=False)
    x = m.Var(value=3.6, lb=3, ub=5)
    y = m.Var()
    m.pwl(x, y, PWL_X[::-1], PWL_Y[::-1])
    m.Equation(y == 2.65)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert x.value[0] == pytest.approx(3.75, abs=1e-7)
    isolated_solve.assert_clean(m)


def test_pwl_duplicate_x_is_rejected_before_solving(isolated_solve, ext):
    m = GEKKO(remote=False)
    x = m.FV(value=1.0)
    y = m.Var()
    m.pwl(x, y, [0, 1, 1, 2], [0, 1, 2, 3])
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert any("strictly increasing" in d["message"] for d in ei.value.diagnostics)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("x0", [1.2, 4.9])
@pytest.mark.parametrize(
    ("target", "x_opt"),
    [
        # Closed forms: on [3.5, 4] y = L(x) has slope 0.6, and 2(x - 4.3) + 0.5 * 0.6 = 0 gives
        # x = 4.15, outside it; on [4, 5] the slope is 0.2: x = 4.3 - 0.05 = 4.25.
        (4.3, 4.25),
        # On [2, 3] the slope is 2: x = 2.9 - 0.5 = 2.4.
        (2.9, 2.4),
    ],
)
def test_pwl_path_across_break_points_converges(isolated_solve, ext, x0, target, x_opt):
    # Review R-22: the exact interpolant has kinks; an iterate path that crosses several of
    # them must still converge to the smooth optimum inside a segment.
    m = GEKKO(remote=False)
    x = m.Var(value=x0, lb=1, ub=5)
    y = m.Var()
    m.pwl(x, y, PWL_X, PWL_Y)
    m.Minimize((x - target) ** 2 + 0.5 * y)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert x.value[0] == pytest.approx(x_opt, abs=1e-6)
    assert y.value[0] == pytest.approx(float(_pwl_line(x_opt)), abs=1e-6)
    # Monotone μ: at most 20; adaptive μ (review N-14): 28 from x0 = 1.2.
    assert m._rust_result.iterations <= 30
    isolated_solve.assert_clean(m)


def _pwl_model(x0, lb, ub, objective, xd=PWL_X, yd=PWL_Y):
    m = GEKKO(remote=False)
    x = m.Var(value=x0, lb=lb, ub=ub)
    y = m.Var()
    m.pwl(x, y, xd, yd)
    objective(m, x, y)
    m.options.SOLVER_EXTENSION = "RUST"
    return m, x, y


@pytest.mark.parametrize("weight", [1.0, 1e4])
@pytest.mark.parametrize("x0", [0.5, 2.5, 4.5])
def test_pwl_optimum_at_a_break_point(isolated_solve, ext, weight, x0):
    # A-32: with a free input pwl uses the segment form, so a kink is a bound of a segment
    # variable. Minimizing y on [0, 6]: the minimum is the break point (2, 0) (GEKKO reports
    # x = 3, y = 0, which is not on the function). The objective weight checks that the penalty
    # weight adapts to the objective's size.
    m, x, y = _pwl_model(x0, 0, 6, lambda m, x, y: m.Minimize(weight * y))
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert x.value[0] == pytest.approx(2.0, abs=1e-6)
    assert y.value[0] == pytest.approx(0.0, abs=1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    ("x0", "lb", "ub", "sense", "x_opt"),
    [
        # Maximum at the upper bound, past the data: L(6) = 3 + 0.2 = 3.2.
        (4.5, 0, 6, "max", 6.0),
        # On [0, 2.5] the maximum is the left end, on the continued first segment: L(0) = 2.
        (1.2, 0, 2.5, "max", 0.0),
    ],
)
def test_pwl_optimum_at_a_bound(isolated_solve, ext, x0, lb, ub, sense, x_opt):
    def obj(m, x, y):
        (m.Maximize if sense == "max" else m.Minimize)(y)

    m, x, y = _pwl_model(x0, lb, ub, obj)
    m.solve(disp=False)
    assert x.value[0] == pytest.approx(x_opt, abs=1e-6)
    assert y.value[0] == pytest.approx(float(_pwl_line(x_opt)), abs=1e-6)
    isolated_solve.assert_clean(m)


def test_pwl_smooth_term_and_kinks(isolated_solve, ext):
    # (x - 3.2)^2 + L(x): on [2, 3] (slope 2) the stationary point is x = 2.2, f = 1.44 - ...
    # closed form f(2.2) = 1 + 0.4 = 1.4; the kink x = 2 gives 1.44 + 0 = 1.44, x = 3 gives
    # 0.04 + 2 = 2.04. Starting left of all break points.
    m, x, y = _pwl_model(0.0, -1, 7, lambda m, x, y: m.Minimize((x - 3.2) ** 2 + y))
    m.solve(disp=False)
    assert x.value[0] == pytest.approx(2.2, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(1.4, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_pwl_nonconvex_minimum_is_a_data_point(isolated_solve, ext):
    # 21 samples of 3 sin(x) on [0, 10]; the minimum of a piecewise-linear function is at a
    # data point (here x = 4.5, the sample nearest 3 pi / 2), reached from x = 5.
    xd = np.linspace(0, 10, 21)
    yd = 3 * np.sin(xd)
    m, x, y = _pwl_model(5.0, 0, 10, lambda m, x, y: m.Minimize(y), xd, yd)
    m.solve(disp=False)
    assert x.value[0] == pytest.approx(4.5, abs=1e-5)
    assert y.value[0] == pytest.approx(float(yd.min()), abs=1e-5)
    assert y.value[0] == pytest.approx(float(np.interp(x.value[0], xd, yd)), abs=1e-6)
    isolated_solve.assert_clean(m)


def test_pwl_decision_in_imode6(isolated_solve, ext):
    # An MV through pwl in dynamic optimization: minimizing y = L(u) at every step puts u at
    # the break point 2 on every interval (no move cost).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 4)
    u = m.MV(4.5, lb=0, ub=6)
    u.STATUS = 1
    u.DCOST = 0
    y = m.Var()
    m.pwl(u, y, PWL_X, PWL_Y)
    m.Minimize(y)
    m.options.IMODE = 6
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert list(u.value[1:]) == pytest.approx([2.0] * 3, abs=1e-6)
    assert list(y.value[1:]) == pytest.approx([0.0] * 3, abs=1e-6)
    isolated_solve.assert_clean(m)


# ---- bspline from data (data=True): Dierckx's smoothing spline on the grid (A-40) -------------


def _bspline_data(xd, yd, Z, xs, ys, **kw):
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(list(xs))
    y = m.Param(list(ys))
    z = m.Var()
    m.bspline(x, y, z, list(xd), list(yd), np.asarray(Z), data=True, **kw)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    return m, np.array(list(z.value), float)


@pytest.mark.parametrize("kx, ky", [(1, 1), (2, 3), (3, 3), (5, 4)])
@pytest.mark.parametrize("sf", [0.0, 0.02, 0.3, None])
def test_bspline_data_matches_scipy(isolated_solve, ext, kx, ky, sf):
    # Uneven x, even y; interpolation (sf = 0), smoothing and the default sf. scipy 1.18's
    # regrid places the same knots here (in some grids with clustered points it chooses others;
    # the fit on equal knots always agrees, docs/numerical/grid-smoothing.md).
    rng = np.random.default_rng(11)
    xd = np.r_[0.0, 0.1, 0.3, 0.35, 0.6, 0.9, 1.2, 1.4, 1.7, 2.0, 2.2, 2.5]
    yd = np.linspace(-1, 1, 10)
    X, Y = np.meshgrid(xd, yd, indexing="ij")
    Z = np.sin(2 * X) * np.cos(2 * Y) + 0.3 * X * Y + 0.02 * rng.standard_normal(X.shape)
    xs = rng.uniform(0, 2.5, 25)
    ys = rng.uniform(-1, 1, 25)
    m, z = _bspline_data(xd, yd, Z, xs, ys, kx=kx, ky=ky, sf=sf)
    s = len(xd) * len(yd) * 0.01 if sf is None else sf
    r = interpolate.RectBivariateSpline(xd, yd, Z, kx=kx, ky=ky, s=s)
    assert z == pytest.approx(r.ev(xs, ys), abs=1e-8)
    isolated_solve.assert_clean(m)


def test_bspline_data_optimization_finds_the_minimum(isolated_solve, ext):
    # z = (x − 0.3)² + (y + 0.2)² sampled on a grid and interpolated (sf = 0): the minimum of the
    # spline is at the minimum of the data's function.
    xd = np.linspace(-1, 1, 9)
    yd = np.linspace(-1, 1, 7)
    X, Y = np.meshgrid(xd, yd, indexing="ij")
    m = GEKKO(remote=False)
    x = m.Var(0.8, lb=-1, ub=1)
    y = m.Var(0.8, lb=-1, ub=1)
    z = m.Var()
    m.bspline(x, y, z, xd, yd, (X - 0.3) ** 2 + (Y + 0.2) ** 2, data=True, sf=0)
    m.Minimize(z)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert (x.value[0], y.value[0]) == pytest.approx((0.3, -0.2), abs=1e-6)
    assert z.value[0] == pytest.approx(0.0, abs=1e-9)
    isolated_solve.assert_clean(m)
