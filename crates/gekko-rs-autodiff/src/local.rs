//! Local (elementary) first and second derivatives.
//!
//! Each function takes the operand value `x` and the already computed result `v = f(x)` so that
//! cheap closed forms can reuse it (e.g. `exp' = v`). Results may be non-finite at domain
//! boundaries (`sqrt'(0)`, `asin'(±1)`); callers check and report them, never replace them.
//!
//! Convention for `abs` at 0 (assumption A-9 in the contracts doc): the derivative is the
//! subgradient 0 and the second derivative is 0. This keeps Newton-type methods well defined at
//! the common starting point `x = 0`; the manifest records `abs` as non-smooth.

use gekko_rs_core::Func;
use std::f64::consts::{LN_10, PI};

/// `f'(x)` given `v = f(x)`.
pub fn d1(f: Func, x: f64, v: f64) -> f64 {
    match f {
        Func::Abs => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Func::Exp => v,
        Func::Log => 1.0 / x,
        Func::Log10 => 1.0 / (x * LN_10),
        Func::Sqrt => 0.5 / v,
        Func::Sin => x.cos(),
        Func::Cos => -x.sin(),
        Func::Tan => 1.0 + v * v,
        Func::Asin => 1.0 / (1.0 - x * x).sqrt(),
        Func::Acos => -1.0 / (1.0 - x * x).sqrt(),
        Func::Atan => 1.0 / (1.0 + x * x),
        Func::Sinh => x.cosh(),
        Func::Cosh => x.sinh(),
        Func::Tanh => 1.0 - v * v,
        Func::Erf => 2.0 / PI.sqrt() * (-x * x).exp(),
        Func::Erfc => -2.0 / PI.sqrt() * (-x * x).exp(),
        Func::Sigmoid => v * (1.0 - v),
    }
}

/// `f''(x)` given `v = f(x)`.
pub fn d2(f: Func, x: f64, v: f64) -> f64 {
    match f {
        Func::Abs => 0.0,
        Func::Exp => v,
        Func::Log => -1.0 / (x * x),
        Func::Log10 => -1.0 / (x * x * LN_10),
        Func::Sqrt => -0.25 / (v * v * v),
        Func::Sin => -v,
        Func::Cos => -v,
        Func::Tan => 2.0 * v * (1.0 + v * v),
        Func::Asin => x / (1.0 - x * x).powf(1.5),
        Func::Acos => -x / (1.0 - x * x).powf(1.5),
        Func::Atan => {
            let d = 1.0 + x * x;
            -2.0 * x / (d * d)
        }
        Func::Sinh => v,
        Func::Cosh => v,
        Func::Tanh => -2.0 * v * (1.0 - v * v),
        Func::Erf => -2.0 * x * (2.0 / PI.sqrt() * (-x * x).exp()),
        Func::Erfc => 2.0 * x * (2.0 / PI.sqrt() * (-x * x).exp()),
        Func::Sigmoid => v * (1.0 - v) * (1.0 - 2.0 * v),
    }
}

/// `f'''(x)` given `v = f(x)`.
pub fn d3(f: Func, x: f64, v: f64) -> f64 {
    match f {
        Func::Abs => 0.0,
        Func::Exp => v,
        Func::Log => 2.0 / (x * x * x),
        Func::Log10 => 2.0 / (x * x * x * LN_10),
        Func::Sqrt => 0.375 / (v * v * v * v * v),
        Func::Sin => -x.cos(),
        Func::Cos => x.sin(),
        Func::Tan => 2.0 * (1.0 + v * v) * (1.0 + 3.0 * v * v),
        Func::Asin => (1.0 + 2.0 * x * x) / (1.0 - x * x).powf(2.5),
        Func::Acos => -(1.0 + 2.0 * x * x) / (1.0 - x * x).powf(2.5),
        Func::Atan => {
            let d = 1.0 + x * x;
            (6.0 * x * x - 2.0) / (d * d * d)
        }
        Func::Sinh => x.cosh(),
        Func::Cosh => x.sinh(),
        Func::Tanh => 2.0 * (3.0 * v * v - 1.0) * (1.0 - v * v),
        Func::Erf => (4.0 * x * x - 2.0) * (2.0 / PI.sqrt() * (-x * x).exp()),
        Func::Erfc => (2.0 - 4.0 * x * x) * (2.0 / PI.sqrt() * (-x * x).exp()),
        Func::Sigmoid => {
            let s = v * (1.0 - v);
            s * (1.0 - 6.0 * s)
        }
    }
}

/// True if `f''` is identically zero (no Hessian contribution).
pub fn is_piecewise_linear(f: Func) -> bool {
    matches!(f, Func::Abs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gekko_rs_core::compile::eval_func;

    /// Fourth-order central difference; truncation O(h^4 |g^(5)|), roundoff O(eps |g| / h).
    /// h = 2e-4 keeps truncation below 1e-12 even for tan near pi/2 (|g^(5)| ~ 1e5 at 1.3).
    fn fd(g: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 2e-4 * x.abs().max(1.0);
        (g(x - 2.0 * h) - 8.0 * g(x - h) + 8.0 * g(x + h) - g(x + 2.0 * h)) / (12.0 * h)
    }

    #[test]
    fn first_and_second_derivatives_match_finite_differences() {
        let pts = [-0.7, -0.3, 0.2, 0.45, 0.8, 1.3, 2.5];
        for f in Func::ALL {
            for &x in &pts {
                let Ok(v) = eval_func(f, x) else { continue };
                // Skip points within 4h of a domain boundary or kink.
                let near = |b: f64| (x - b).abs() < 5e-3;
                if near(0.0) || near(1.0) || near(-1.0) {
                    continue;
                }
                if eval_func(f, x - 2e-3).is_err() || eval_func(f, x + 2e-3).is_err() {
                    continue;
                }
                let g = |t: f64| eval_func(f, t).unwrap();
                let a1 = d1(f, x, v);
                let n1 = fd(g, x);
                assert!(
                    (a1 - n1).abs() <= 1e-9 * a1.abs().max(1.0),
                    "{f:?}'({x}) analytic {a1} vs fd {n1}"
                );
                let gp = |t: f64| d1(f, t, eval_func(f, t).unwrap());
                let a2 = d2(f, x, v);
                let n2 = fd(gp, x);
                assert!(
                    (a2 - n2).abs() <= 1e-8 * a2.abs().max(1.0),
                    "{f:?}''({x}) analytic {a2} vs fd {n2}"
                );
                let gpp = |t: f64| d2(f, t, eval_func(f, t).unwrap());
                let a3 = d3(f, x, v);
                let n3 = fd(gpp, x);
                assert!(
                    (a3 - n3).abs() <= 1e-7 * a3.abs().max(1.0),
                    "{f:?}'''({x}) analytic {a3} vs fd {n3}"
                );
            }
        }
    }

    #[test]
    fn boundaries_are_non_finite_not_clamped() {
        assert!(!d1(Func::Sqrt, 0.0, 0.0).is_finite());
        assert!(!d1(Func::Asin, 1.0, eval_func(Func::Asin, 1.0).unwrap()).is_finite());
        assert_eq!(d1(Func::Abs, 0.0, 0.0), 0.0);
    }
}
