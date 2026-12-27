# Data-defined GEKKO objects: cspline, bspline, pwl

**Status:** `cspline` (natural cubic spline, A-29), `bspline` (FITPACK B-spline knots and Dierckx
smoothing fit, A-30 / A-40), and `pwl` (exact piecewise-linear interpolant with complementarity
segment form under optimization, A-32) implemented.
IR design: [ADR-0015](../decisions/0015-data-defined-functions.md). Data files: ADR-0009.

## Semantics and validation

### cspline (A-29)

`m.cspline` builds a natural cubic spline (`Table::natural_cubic`, second derivatives `M[0] = M[n−1] = 0`)
through the sorted `(x, y)` data points:

```text
h[i-1] M[i-1] + 2 (h[i-1] + h[i]) M[i] + h[i] M[i+1] = 6 (s[i] − s[i-1]),   M[0] = M[n-1] = 0
```

where `h[i] = x[i+1] − x[i]` and `s[i] = (y[i+1] − y[i]) / h[i]`. Outside the data range, the first
and last cubic pieces continue analytically. GEKKO sorts the data; duplicate `x` values are rejected
with `InvalidModel`.

Validation against `scipy.interpolate.CubicSpline(bc_type="natural")`:
- Equal spacing (`gekko_examples.ipynb` spline, `x = 0..5` evaluated over `[-1, 6]` in IMODE 2):
  matches SciPy inside and outside the data range to `1e-11`.
- Unequal spacing (`examples/test_cspline.py`, 50 random points in `[10, 20]`, and unsorted
  nonuniform data): matches SciPy's natural cubic spline to `1e-10` with smooth `C²` derivatives
  everywhere; `test_cspline.py` converges to the natural spline's minimum `y = −17.4465`.
- Tests: `table::tests::natural_cubic_matches_scipy_inside_and_outside`,
  `table::tests::natural_cubic_derivatives_match_finite_differences`,
  `test_splines.py::test_cspline_imode2_matches_scipy`,
  `test_splines.py::test_cspline_unequal_spacing_matches_scipy_natural`, and
  `test_splines.py::test_cspline_corpus_example_reaches_natural_minimum`.

### bspline with knots and coefficients (A-30)

`m.bspline` with explicit knots and coefficients (`Table::bspline2`) evaluates the tensor-product
B-spline matching FITPACK `bisplev` (`scipy.interpolate.bisplev`): coefficient layout
`c[i*(ny-ky-1)+j]` with arguments clamped to the knot span so the surface is constant outside the
domain. Checked against `bisplev` on Bézier knots (`test_bspline.py`, `z = x y` on `[-1, 1]²`),
interior knots, and mixed degrees `(3, 2)` (`test_splines.py::test_bspline_knots_imode2_matches_fitpack`).

Derivatives outside the knot span: when `x` or `y` is clamped to the boundary, the evaluator
returns the partials at the clamped boundary point (e.g., `∂z/∂x = y`, `∂z/∂y = x` on `z = x y`)
rather than zero. With zero partials an interior-point method can stall in the flat exterior
region; with boundary partials `test_bspline.py` (minimize `z` over `[-10, 10]²`) reliably moves
to the minimizing corner `z = −1` (A-30).

`m.bspline(..., data=True)` fits Dierckx's smoothing spline to rectangular grid data using
smoothing factor `sf` (matching FITPACK `regrid` / `scipy.interpolate.RectBivariateSpline`); see
[grid-smoothing.md](grid-smoothing.md) and contracts A-40.

### pwl (A-32)

The native Rust solver evaluates `m.pwl` exactly as the piecewise-linear interpolant through the
sorted data points, continuing the first and last segments linearly outside the data range, and
adds no extraneous penalty terms to the user objective:

- With a fixed input (constant or fixed parameter), the interpolant is evaluated directly via
  `Table::piecewise_linear`.
- With an input the solver can move, `pwl` is lowered to the segment form with complementarity
  conditions ([complementarity.md](complementarity.md)): an optimum sitting at a break point (where
  the raw interpolant has a kink and no KKT point) converges cleanly, and `y` always remains on the
  interpolant curve. Answers are local optima where `L` is nonconvex.
