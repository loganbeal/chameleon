# Smoothing spline on a rectangular grid (`bspline`, data=True)

**Status:** implemented 2026-12-11 (contracts A-40). Code: `gekko_rs_core::grid_fit`
(`smoothing_grid_spline`); used by lowering for `m.bspline(..., data=True)`, which then evaluates
the surface as a knots-and-coefficients B-spline (A-30).

## Problem

Data z_ij at x_1 < … < x_mx, y_1 < … < y_my; degrees kx, ky (1–5); smoothing factor s ≥ 0 (GEKKO
default mx·my·0.01). Find a tensor-product spline S on knots chosen from the data with
fp = Σ_ij (z_ij − S(x_i, y_j))² = s (within 0.001 s), as smooth as possible: the sum of squared
jumps of the k-th derivatives across the interior knots is least.

## Method (Dierckx 1982, 1993 ch. 10)

1. s = 0: interpolation. Interior knots at x_{(k+1)/2+1}, … for odd k (not-a-knot), at midpoints
   for even k; fp = 0.
2. s > 0: least-squares splines on growing knot sets, starting from none (one polynomial patch,
   fp₀). If fp₀ ≤ s that patch is the answer. Otherwise each round adds knots in one direction:
   x when it asks for fewer knots than y, y when it asks for fewer than x, alternating on ties; at
   most 2× the previous round's count, scaled by fp's last reduction. A knot goes to the middle
   data point of the interval with the largest residual sum (points on a knot count half to each
   side). Rounds stop when fp ≤ s or every data point is a knot (interpolation).
3. Smoothing on the final knots: the jump rows J_x, J_y (fpdisc scaling ((n − 2k − 1)/(b − a))^k)
   enter with weight 1/p, C = [B_x; J_x/p]⁺ [Z 0; 0 0] ([B_y; J_y/p]⁺)ᵀ. p = 0 is the polynomial,
   p = ∞ the least-squares spline; p starts at 1 and is updated by rational interpolation of
   f(p) = fp(p) − s through three points with bracket safeguards (factors 0.04, 0.1, 0.9), at most
   20 iterations.

The least-squares problems are solved by dense Householder QR one direction at a time (the
tensor structure keeps them small: (mx + knots) × (x coefficients), then the same in y).

## Errors

Degree outside 1–5, k + 1 or fewer points in a direction, non-increasing or non-finite data, a
z of the wrong size, s < 0, or a smoothing iteration that cannot reach s (s far too small,
rank-deficient fit) raise `InvalidModel` naming the object before solving.

## Validation

| Check | Result |
|---|---|
| Interpolation reproduces the data, degrees (3,3), (1,1), (2,3), (5,4) | 1e-10 (`grid_fit` unit test) |
| A cubic polynomial is one patch with fp = 0 | unit test |
| fp = s within 0.1 % for s = 0.5, 2, 10 on a tanh surface | unit test |
| 180 random cases (3 functions, 3 grid shapes with clustered random x, 4 degree pairs, 5 values of s) against scipy 1.18 `RectBivariateSpline` | 155 agree to 1e-8; the other 25 are smoothing cases where scipy places different knots (all 25 with knot sets that differ; whenever the knots are equal the fits agree to 1e-8). scipy's regrid does not keep the knots of earlier rounds in those cases (for one data set its knots for s = 0.3, 0.1, 0.02 are [0.5], [0.25, 0.375], [0.25]), which the published method does |
| Uneven x grid, degrees and s as above, against scipy | 1e-8 (`test_bspline_data_matches_scipy`) |

References: P. Dierckx, SIAM J. Numer. Anal. 19 (1982) 1286–1304; *Curve and Surface Fitting with
Splines*, Oxford 1993; Golub & Van Loan, *Matrix Computations*, §5.2.
