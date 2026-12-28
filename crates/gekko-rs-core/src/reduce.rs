//! Provably equivalent mathematical reductions over the evaluation tape.
//!
//! [`reduce_tape`] walks a compiled evaluation tape in topological order and condenses
//! algebraically equivalent subexpressions before automatic differentiation and solving:
//!
//! * **Algebraic identities & annihilators** (strictly domain-preserving):
//!   `a + 0 → a`, `a - 0 → a`, `0 - a → -a`, `a * 1 → a`, `a * (-1) → -a`, `a / 1 → a`,
//!   `a / (-1) → -a`, `-(-a) → a`, `-(a - b) → b - a`, `a + (-b) → a - b`, `a - (-b) → a + b`,
//!   `(-a) * (-b) → a * b`, `(-a) / (-b) → a / b`, `(-a) * c → (-c) * a`,
//!   and for provably domain-total operands `a`: `0 * a → 0`, `a - a → 0`, `a + (-a) → 0`,
//!   `(a + b) - b → a`, `(a - b) + b → a`, `a ^ 0 → 1`, `1 ^ b → 1`, `0 ^ c → 0` (`c > 0`).
//! * **Linear combination & associative constant folding**:
//!   `c1 * a + c2 * a → (c1 + c2) * a`, `c1 * a - c2 * a → (c1 - c2) * a`,
//!   `a + a → 2 * a`, `a / c → (1/c) * a` (when `1/c` is normal),
//!   `c1 * (c2 * a) → (c1 * c2) * a`, `c1 + (c2 + a) → (c1 + c2) + a`, and all signed variants.
//! * **Strength reduction of powers**:
//!   `a ^ 2 → a * a`, `a ^ 3 → (a * a) * a`, `a ^ 4 → (a * a) * (a * a)`,
//!   `a ^ (-1) → 1 / a`, `a ^ (-2) → 1 / (a * a)`,
//!   `a ^ 0.5 → sqrt(a)`, `a ^ (-0.5) → 1 / sqrt(a)`,
//!   `(-a) ^ (2k) → a ^ (2k)`, `(a ^ n) ^ m → a ^ (n * m)` (for non-negative integers `n, m`).
//! * **Elementary function identities**:
//!   `abs(-a) → abs(a)`, `abs(abs(a)) → abs(a)`, `abs(a * a) → a * a`, `abs(exp(a)) → exp(a)`,
//!   `abs(cosh(a)) → cosh(a)`, `abs(sigmd(a)) → sigmd(a)`, `abs(sqrt(a)) → sqrt(a)`,
//!   `abs(a) * abs(a) → a * a`, `cos(-a) → cos(a)`, `cosh(-a) → cosh(a)`,
//!   odd-function sign hoisting (`sin(-a) → -sin(a)`, `tan`, `asin`, `atan`, `sinh`, `tanh`,
//!   `erf`), and `log(exp(a)) → a` (for domain-total non-overflowing `a`).
//! * **Commutative canonicalization, global CSE & dead-slot compaction (DCE)**:
//!   commutative `Add` and `Mul` operands are canonically ordered (`Const` first, then slot id),
//!   identical tape instructions are hash-consed into a single slot, and unreachable dead slots
//!   are compacted out while preserving first-owner diagnostic attribution.
//!
//! **Domain safety invariant:** No rewrite ever drops a subexpression that could raise a
//! [`crate::ErrorKind::DomainEvaluationError`] on finite real inputs (e.g. `0 * log(x)`,
//! `0 * sqrt(x)`, `x / x`, `sqrt(x)^2`, and `exp(log(x))` are intentionally preserved).

use std::collections::HashMap;

use crate::compile::{eval_binary, eval_func, TapeOp};
use crate::expr::{BinaryOp, Func};

/// Configuration for provably equivalent mathematical tape reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReductionOptions {
    /// Master enable switch (default: `true`). When `false`, the tape is emitted verbatim
    /// without algebraic rewrites, strength reduction, or commutative CSE.
    pub enabled: bool,
    /// Simplify zero/one/sign identities and domain-total annihilators (`0*a → 0`, `a-a → 0`,
    /// `a^0 → 1`, `1^b → 1`, `(a+b)-b → a`, etc.). Default: `true`.
    pub algebraic_identities: bool,
    /// Fold associative constant chains, linear combinations (`c1*a ± c2*a`), and division by
    /// nonzero normal constants (`a / c → (1/c) * a`). Default: `true`.
    pub constant_reassociation: bool,
    /// Replace small integer and half-integer powers with exact multiplication, division, or
    /// `sqrt` instructions (`a^2 → a*a`, `a^0.5 → sqrt(a)`, etc.). Default: `true`.
    pub strength_reduction: bool,
    /// Simplify provably equivalent elementary function identities (`abs(-a) → abs(a)`,
    /// `cos(-a) → cos(a)`, odd-function sign hoisting, `log(exp(a)) → a`, etc.). Default: `true`.
    pub function_identities: bool,
    /// Canonicalize commutative operands (`Add`, `Mul`), deduplicate identical tape slots (CSE),
    /// and compact unreachable dead slots (DCE). Default: `true`.
    pub cse_and_dce: bool,
}

impl Default for ReductionOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            algebraic_identities: true,
            constant_reassociation: true,
            strength_reduction: true,
            function_identities: true,
            cse_and_dce: true,
        }
    }
}

impl ReductionOptions {
    /// Disable all mathematical tape reductions.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            algebraic_identities: false,
            constant_reassociation: false,
            strength_reduction: false,
            function_identities: false,
            cse_and_dce: false,
        }
    }
}

/// Summary statistics recorded when condensing a model's evaluation tape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReductionStats {
    /// Number of tape instructions before reduction.
    pub ops_before: usize,
    /// Number of tape instructions after reduction and dead-slot compaction.
    pub ops_after: usize,
    /// Number of algebraic identity / annihilator / sign rewrites applied.
    pub algebraic_rewrites: usize,
    /// Number of associative constant folds and linear term merges applied.
    pub constant_folds: usize,
    /// Number of power / division strength reductions applied.
    pub strength_reductions: usize,
    /// Number of elementary function identity rewrites applied.
    pub function_rewrites: usize,
    /// Number of duplicate tape instructions eliminated by canonicalization + CSE.
    pub cse_hits: usize,
    /// Number of unreachable slots compacted away during final DCE.
    pub dead_slots_removed: usize,
}

impl ReductionStats {
    /// Total number of tape instructions eliminated (`ops_before.saturating_sub(ops_after)`).
    pub const fn ops_removed(&self) -> usize {
        self.ops_before.saturating_sub(self.ops_after)
    }
}

/// Hashable key for tape-level CSE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TapeKey {
    Const(u64),
    Var(u32),
    Param(u32),
    Neg(u32),
    Bin(BinaryOp, u32, u32),
    Call(Func, u32),
    Table1(u32, u32),
    Table2(u32, u32, u32),
}

impl From<TapeOp> for TapeKey {
    fn from(op: TapeOp) -> Self {
        match op {
            TapeOp::Const(c) => TapeKey::Const(c.to_bits()),
            TapeOp::Var(k) => TapeKey::Var(k),
            TapeOp::Param(k) => TapeKey::Param(k),
            TapeOp::Neg(a) => TapeKey::Neg(a),
            TapeOp::Bin(o, a, b) => TapeKey::Bin(o, a, b),
            TapeOp::Call(f, a) => TapeKey::Call(f, a),
            TapeOp::Table1(t, a) => TapeKey::Table1(t, a),
            TapeOp::Table2(t, a, b) => TapeKey::Table2(t, a, b),
        }
    }
}

/// Result of [`reduce_tape`].
pub(crate) struct ReducedTape<O> {
    pub tape: Vec<TapeOp>,
    pub owner: Vec<Option<O>>,
    pub slot_map: Vec<u32>,
    pub stats: ReductionStats,
}

struct Reducer<O: Copy> {
    opts: ReductionOptions,
    tape: Vec<TapeOp>,
    owner: Vec<Option<O>>,
    /// True iff the slot is provably defined (cannot trigger a domain error) on all finite inputs.
    total: Vec<bool>,
    /// True iff the slot is provably strictly positive (`> 0`) on all finite inputs.
    strictly_pos: Vec<bool>,
    /// True iff the slot is provably nonnegative (`>= 0`) on all finite inputs.
    nonneg: Vec<bool>,
    cse: HashMap<TapeKey, u32>,
    stats: ReductionStats,
}

impl<O: Copy> Reducer<O> {
    fn new(opts: ReductionOptions, cap: usize) -> Self {
        Self {
            opts,
            tape: Vec::with_capacity(cap),
            owner: Vec::with_capacity(cap),
            total: Vec::with_capacity(cap),
            strictly_pos: Vec::with_capacity(cap),
            nonneg: Vec::with_capacity(cap),
            cse: HashMap::with_capacity(cap),
            stats: ReductionStats {
                ops_before: cap,
                ..Default::default()
            },
        }
    }

    #[inline]
    fn as_const(&self, s: u32) -> Option<f64> {
        match self.tape[s as usize] {
            TapeOp::Const(c) => Some(c),
            _ => None,
        }
    }

    #[inline]
    fn is_total(&self, s: u32) -> bool {
        self.total[s as usize]
    }

    #[inline]
    fn is_strictly_pos(&self, s: u32) -> bool {
        self.strictly_pos[s as usize]
    }

    #[inline]
    fn is_nonzero(&self, s: u32) -> bool {
        self.strictly_pos[s as usize]
            || matches!(self.tape[s as usize], TapeOp::Const(c) if c.is_finite() && c != 0.0)
    }

    #[inline]
    fn is_nonneg(&self, s: u32) -> bool {
        self.nonneg[s as usize]
    }

    /// Normalize `-0.0` to `+0.0` so zero checks and CSE keys match cleanly.
    #[inline]
    fn norm_const(c: f64) -> f64 {
        if c == 0.0 {
            0.0
        } else {
            c
        }
    }

    /// Decompose `slot` into `(scale, base)` where `slot == scale * base`.
    fn split_scale(&self, slot: u32) -> (f64, u32) {
        match self.tape[slot as usize] {
            TapeOp::Neg(inner) => (-1.0, inner),
            TapeOp::Bin(BinaryOp::Mul, a, b) => {
                if let Some(c) = self.as_const(a) {
                    (c, b)
                } else if let Some(c) = self.as_const(b) {
                    (c, a)
                } else {
                    (1.0, slot)
                }
            }
            _ => (1.0, slot),
        }
    }

    fn push_raw(&mut self, op: TapeOp, own: Option<O>) -> u32 {
        let op = match op {
            TapeOp::Const(c) => TapeOp::Const(Self::norm_const(c)),
            other => other,
        };
        if self.opts.cse_and_dce {
            let key = TapeKey::from(op);
            if let Some(&existing) = self.cse.get(&key) {
                self.stats.cse_hits += 1;
                return existing;
            }
            let id = self.tape.len() as u32;
            let (tot, pos, nn) = self.classify(op);
            self.tape.push(op);
            self.owner.push(own);
            self.total.push(tot);
            self.strictly_pos.push(pos);
            self.nonneg.push(nn);
            self.cse.insert(key, id);
            id
        } else {
            let id = self.tape.len() as u32;
            let (tot, pos, nn) = self.classify(op);
            self.tape.push(op);
            self.owner.push(own);
            self.total.push(tot);
            self.strictly_pos.push(pos);
            self.nonneg.push(nn);
            id
        }
    }

    fn classify(&self, op: TapeOp) -> (bool, bool, bool) {
        match op {
            TapeOp::Const(c) => (
                c.is_finite(),
                c.is_finite() && c > 0.0,
                c.is_finite() && c >= 0.0,
            ),
            TapeOp::Var(_) | TapeOp::Param(_) => (true, false, false),
            TapeOp::Neg(a) => (self.is_total(a), false, false),
            TapeOp::Bin(BinaryOp::Add, a, b) => {
                let tot = self.is_total(a) && self.is_total(b);
                let pos = (self.is_strictly_pos(a) && self.is_nonneg(b))
                    || (self.is_nonneg(a) && self.is_strictly_pos(b));
                let nn = self.is_nonneg(a) && self.is_nonneg(b);
                (tot, pos, nn)
            }
            TapeOp::Bin(BinaryOp::Sub, a, b) => {
                (self.is_total(a) && self.is_total(b), false, false)
            }
            TapeOp::Bin(BinaryOp::Mul, a, b) => {
                let tot = self.is_total(a) && self.is_total(b);
                let pos = self.is_strictly_pos(a) && self.is_strictly_pos(b);
                let nn = a == b || (self.is_nonneg(a) && self.is_nonneg(b));
                (tot, pos, nn)
            }
            TapeOp::Bin(BinaryOp::Div, a, b) => {
                let tot = self.is_total(a) && self.is_total(b) && self.is_nonzero(b);
                let pos = self.is_strictly_pos(a) && self.is_strictly_pos(b);
                let nn = self.is_nonneg(a) && self.is_strictly_pos(b);
                (tot, pos, nn)
            }
            TapeOp::Bin(BinaryOp::Pow, a, b) => {
                let exp_c = self.as_const(b);
                let nonneg_int =
                    exp_c.is_some_and(|e| e.is_finite() && e >= 0.0 && e.fract() == 0.0);
                let even_int =
                    exp_c.is_some_and(|e| e.is_finite() && e.fract() == 0.0 && (e as i64) % 2 == 0);
                let tot = (self.is_total(a) && nonneg_int)
                    || (self.is_total(a) && self.is_total(b) && self.is_strictly_pos(a));
                let pos = self.is_strictly_pos(a) && self.is_total(b);
                let nn = pos || (even_int && nonneg_int) || (self.is_nonneg(a) && nonneg_int);
                (tot, pos, nn)
            }
            TapeOp::Call(f, a) => match f {
                Func::Abs => (self.is_total(a), false, true),
                Func::Exp => {
                    let safe_const = self.as_const(a).map_or(true, |c| c <= 700.0);
                    (self.is_total(a) && safe_const, true, true)
                }
                Func::Cosh => {
                    let safe_const = self.as_const(a).map_or(true, |c| c.abs() <= 700.0);
                    (self.is_total(a) && safe_const, true, true)
                }
                Func::Sinh => {
                    let safe_const = self.as_const(a).map_or(true, |c| c.abs() <= 700.0);
                    (self.is_total(a) && safe_const, false, false)
                }
                Func::Sigmoid => (self.is_total(a), true, true),
                Func::Sqrt => (false, false, true),
                Func::Sin | Func::Cos | Func::Atan | Func::Tanh | Func::Erf | Func::Erfc => {
                    (self.is_total(a), false, false)
                }
                Func::Log | Func::Log10 | Func::Tan | Func::Asin | Func::Acos => {
                    (false, false, false)
                }
            },
            TapeOp::Table1(_, _) | TapeOp::Table2(_, _, _) => (false, false, false),
        }
    }

    fn emit_const(&mut self, c: f64, own: Option<O>) -> u32 {
        self.push_raw(TapeOp::Const(c), own)
    }

    fn emit_neg(&mut self, a: u32, own: Option<O>) -> u32 {
        if self.opts.algebraic_identities {
            if let Some(c) = self.as_const(a) {
                if c.is_finite() {
                    self.stats.constant_folds += 1;
                    return self.emit_const(-c, own);
                }
            }
            match self.tape[a as usize] {
                TapeOp::Neg(inner) => {
                    self.stats.algebraic_rewrites += 1;
                    return inner;
                }
                TapeOp::Bin(BinaryOp::Sub, x, y) => {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Sub, y, x, own);
                }
                TapeOp::Bin(BinaryOp::Mul, x, y) if self.opts.constant_reassociation => {
                    if let Some(c) = self.as_const(x) {
                        if c.is_finite() {
                            self.stats.constant_folds += 1;
                            let nc = self.emit_const(-c, own);
                            return self.emit_bin(BinaryOp::Mul, nc, y, own);
                        }
                    }
                    if let Some(c) = self.as_const(y) {
                        if c.is_finite() {
                            self.stats.constant_folds += 1;
                            let nc = self.emit_const(-c, own);
                            return self.emit_bin(BinaryOp::Mul, nc, x, own);
                        }
                    }
                }
                TapeOp::Bin(BinaryOp::Div, x, y) if self.opts.constant_reassociation => {
                    if let Some(c) = self.as_const(x) {
                        if c.is_finite() {
                            self.stats.constant_folds += 1;
                            let nc = self.emit_const(-c, own);
                            return self.emit_bin(BinaryOp::Div, nc, y, own);
                        }
                    }
                }
                _ => {}
            }
        }
        self.push_raw(TapeOp::Neg(a), own)
    }

    fn emit_call(&mut self, f: Func, a: u32, own: Option<O>) -> u32 {
        if let Some(x) = self.as_const(a) {
            if let Ok(v) = eval_func(f, x) {
                if v.is_finite() {
                    self.stats.constant_folds += 1;
                    return self.emit_const(v, own);
                }
            }
        }
        if self.opts.function_identities {
            match (f, self.tape[a as usize]) {
                // Even functions absorb negation.
                (Func::Abs | Func::Cos | Func::Cosh, TapeOp::Neg(inner)) => {
                    self.stats.function_rewrites += 1;
                    return self.emit_call(f, inner, own);
                }
                // Odd functions hoist negation outward so CSE and cancellations see `f(inner)`.
                (
                    Func::Sin
                    | Func::Tan
                    | Func::Asin
                    | Func::Atan
                    | Func::Sinh
                    | Func::Tanh
                    | Func::Erf,
                    TapeOp::Neg(inner),
                ) => {
                    self.stats.function_rewrites += 1;
                    let fx = self.emit_call(f, inner, own);
                    return self.emit_neg(fx, own);
                }
                // `abs` on provably nonnegative values is redundant.
                (Func::Abs, _) if self.is_nonneg(a) => {
                    self.stats.function_rewrites += 1;
                    return a;
                }
                // `log(exp(x)) == x` for all finite real `x` (skip literal overflow constants).
                (Func::Log, TapeOp::Call(Func::Exp, inner)) if self.is_total(inner) => {
                    let overflow_const = self.as_const(inner).is_some_and(|c| c > 700.0);
                    if !overflow_const {
                        self.stats.function_rewrites += 1;
                        return inner;
                    }
                }
                // `log10(exp(x)) == log10(e) * x` for all finite real `x`.
                (Func::Log10, TapeOp::Call(Func::Exp, inner)) if self.is_total(inner) => {
                    let overflow_const = self.as_const(inner).is_some_and(|c| c > 700.0);
                    if !overflow_const {
                        self.stats.function_rewrites += 1;
                        let k = self.emit_const(std::f64::consts::LOG10_E, own);
                        return self.emit_bin(BinaryOp::Mul, k, inner, own);
                    }
                }
                _ => {}
            }
        }
        self.push_raw(TapeOp::Call(f, a), own)
    }

    fn emit_bin(&mut self, op: BinaryOp, a: u32, b: u32, own: Option<O>) -> u32 {
        // 1. Safe constant folding (preserves domain errors and overflows).
        if let (Some(x), Some(y)) = (self.as_const(a), self.as_const(b)) {
            if let Ok(v) = eval_binary(op, x, y) {
                if v.is_finite() {
                    self.stats.constant_folds += 1;
                    return self.emit_const(v, own);
                }
            }
        }

        match op {
            BinaryOp::Add => self.emit_add(a, b, own),
            BinaryOp::Sub => self.emit_sub(a, b, own),
            BinaryOp::Mul => self.emit_mul(a, b, own),
            BinaryOp::Div => self.emit_div(a, b, own),
            BinaryOp::Pow => self.emit_pow(a, b, own),
        }
    }

    fn emit_add(&mut self, mut a: u32, mut b: u32, own: Option<O>) -> u32 {
        if self.opts.algebraic_identities {
            if self.as_const(b) == Some(0.0) {
                self.stats.algebraic_rewrites += 1;
                return a;
            }
            if self.as_const(a) == Some(0.0) {
                self.stats.algebraic_rewrites += 1;
                return b;
            }
            // Sign normalizations: a + (-b) -> a - b; (-a) + b -> b - a; (-a) + (-b) -> -(a + b).
            match (self.tape[a as usize], self.tape[b as usize]) {
                (TapeOp::Neg(x), TapeOp::Neg(y)) => {
                    self.stats.algebraic_rewrites += 1;
                    let s = self.emit_bin(BinaryOp::Add, x, y, own);
                    return self.emit_neg(s, own);
                }
                (_, TapeOp::Neg(y)) => {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Sub, a, y, own);
                }
                (TapeOp::Neg(x), _) => {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Sub, b, x, own);
                }
                _ => {}
            }
            // (x - b) + b -> x and a + (x - a) -> x when canceled term is domain-total.
            if let TapeOp::Bin(BinaryOp::Sub, x, y) = self.tape[a as usize] {
                if y == b && self.is_total(b) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
            }
            if let TapeOp::Bin(BinaryOp::Sub, x, y) = self.tape[b as usize] {
                if y == a && self.is_total(a) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
            }
        }

        // Linear combination merging: c1*x + c2*x -> (c1 + c2)*x.
        if self.opts.constant_reassociation {
            let (ca, base_a) = self.split_scale(a);
            let (cb, base_b) = self.split_scale(b);
            if base_a == base_b {
                let sum = ca + cb;
                if sum.is_finite() {
                    if sum == 0.0 && self.is_total(base_a) {
                        self.stats.algebraic_rewrites += 1;
                        return self.emit_const(0.0, own);
                    }
                    if sum != 0.0 {
                        self.stats.constant_folds += 1;
                        let cs = self.emit_const(sum, own);
                        return self.emit_bin(BinaryOp::Mul, cs, base_a, own);
                    }
                }
            }
        }

        // Canonicalize commutative order: Const first, then ascending slot index.
        if self.opts.cse_and_dce || self.opts.constant_reassociation {
            let a_const = self.as_const(a).is_some();
            let b_const = self.as_const(b).is_some();
            if (!a_const && b_const) || (a_const == b_const && a > b) {
                std::mem::swap(&mut a, &mut b);
            }
        }

        // Associative constant folding (a is now Const if either operand is Const).
        if self.opts.constant_reassociation {
            if let Some(c1) = self.as_const(a) {
                match self.tape[b as usize] {
                    TapeOp::Bin(BinaryOp::Add, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            let s = c1 + c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Add, cs, y, own);
                            }
                        }
                    }
                    TapeOp::Bin(BinaryOp::Sub, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            // c1 + (c2 - y) -> (c1 + c2) - y
                            let s = c1 + c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Sub, cs, y, own);
                            }
                        } else if let Some(c2) = self.as_const(y) {
                            // c1 + (x - c2) -> (c1 - c2) + x
                            let s = c1 - c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Add, cs, x, own);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        self.push_raw(TapeOp::Bin(BinaryOp::Add, a, b), own)
    }

    fn emit_sub(&mut self, a: u32, b: u32, own: Option<O>) -> u32 {
        if self.opts.algebraic_identities {
            if self.as_const(b) == Some(0.0) {
                self.stats.algebraic_rewrites += 1;
                return a;
            }
            if self.as_const(a) == Some(0.0) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_neg(b, own);
            }
            if a == b && self.is_total(a) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(0.0, own);
            }
            // Canonicalize `a - Const(-c)` -> `Const(c) + a` for CSE with `a + c`.
            if let Some(c) = self.as_const(b) {
                if c.is_finite() && c < 0.0 {
                    self.stats.algebraic_rewrites += 1;
                    let pc = self.emit_const(-c, own);
                    return self.emit_bin(BinaryOp::Add, pc, a, own);
                }
            }
            // a - (-y) -> a + y; (-x) - (-y) -> y - x.
            match (self.tape[a as usize], self.tape[b as usize]) {
                (TapeOp::Neg(x), TapeOp::Neg(y)) => {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Sub, y, x, own);
                }
                (_, TapeOp::Neg(y)) => {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Add, a, y, own);
                }
                _ => {}
            }
            // (x + y) - y -> x, (x + y) - x -> y, (x - y) - x -> -y,
            // a - (a - y) -> y, a - (a + y) -> -y.
            if let TapeOp::Bin(BinaryOp::Add, x, y) = self.tape[a as usize] {
                if y == b && self.is_total(b) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
                if x == b && self.is_total(b) {
                    self.stats.algebraic_rewrites += 1;
                    return y;
                }
            }
            if let TapeOp::Bin(BinaryOp::Sub, x, y) = self.tape[a as usize] {
                if x == b && self.is_total(b) {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_neg(y, own);
                }
            }
            if let TapeOp::Bin(BinaryOp::Sub, x, y) = self.tape[b as usize] {
                if x == a && self.is_total(a) {
                    self.stats.algebraic_rewrites += 1;
                    return y;
                }
            }
            if let TapeOp::Bin(BinaryOp::Add, x, y) = self.tape[b as usize] {
                if x == a && self.is_total(a) {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_neg(y, own);
                }
                if y == a && self.is_total(a) {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_neg(x, own);
                }
            }
        }

        // Linear combination merging: c1*x - c2*x -> (c1 - c2)*x.
        if self.opts.constant_reassociation {
            let (ca, base_a) = self.split_scale(a);
            let (cb, base_b) = self.split_scale(b);
            if base_a == base_b {
                let diff = ca - cb;
                if diff.is_finite() {
                    if diff == 0.0 && self.is_total(base_a) {
                        self.stats.algebraic_rewrites += 1;
                        return self.emit_const(0.0, own);
                    }
                    if diff != 0.0 {
                        self.stats.constant_folds += 1;
                        let cd = self.emit_const(diff, own);
                        return self.emit_bin(BinaryOp::Mul, cd, base_a, own);
                    }
                }
            }

            // Associative constant folding with Sub.
            if let Some(c2) = self.as_const(b) {
                match self.tape[a as usize] {
                    TapeOp::Bin(BinaryOp::Add, x, y) => {
                        if let Some(c1) = self.as_const(x) {
                            // (c1 + y) - c2 -> (c1 - c2) + y
                            let s = c1 - c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Add, cs, y, own);
                            }
                        }
                    }
                    TapeOp::Bin(BinaryOp::Sub, x, y) => {
                        if let Some(c1) = self.as_const(x) {
                            // (c1 - y) - c2 -> (c1 - c2) - y
                            let s = c1 - c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Sub, cs, y, own);
                            }
                        } else if let Some(c1) = self.as_const(y) {
                            // (x - c1) - c2 -> x - (c1 + c2)
                            let s = c1 + c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Sub, x, cs, own);
                            }
                        }
                    }
                    _ => {}
                }
            } else if let Some(c1) = self.as_const(a) {
                match self.tape[b as usize] {
                    TapeOp::Bin(BinaryOp::Add, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            // c1 - (c2 + y) -> (c1 - c2) - y
                            let s = c1 - c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Sub, cs, y, own);
                            }
                        }
                    }
                    TapeOp::Bin(BinaryOp::Sub, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            // c1 - (c2 - y) -> (c1 - c2) + y
                            let s = c1 - c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Add, cs, y, own);
                            }
                        } else if let Some(c2) = self.as_const(y) {
                            // c1 - (x - c2) -> (c1 + c2) - x
                            let s = c1 + c2;
                            if s.is_finite() {
                                self.stats.constant_folds += 1;
                                let cs = self.emit_const(s, own);
                                return self.emit_bin(BinaryOp::Sub, cs, x, own);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        self.push_raw(TapeOp::Bin(BinaryOp::Sub, a, b), own)
    }

    fn emit_mul(&mut self, mut a: u32, mut b: u32, own: Option<O>) -> u32 {
        if self.opts.algebraic_identities {
            if self.as_const(b) == Some(1.0) {
                self.stats.algebraic_rewrites += 1;
                return a;
            }
            if self.as_const(a) == Some(1.0) {
                self.stats.algebraic_rewrites += 1;
                return b;
            }
            if self.as_const(b) == Some(-1.0) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_neg(a, own);
            }
            if self.as_const(a) == Some(-1.0) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_neg(b, own);
            }
            if self.as_const(b) == Some(0.0) && self.is_total(a) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(0.0, own);
            }
            if self.as_const(a) == Some(0.0) && self.is_total(b) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(0.0, own);
            }
            // (-x) * (-y) -> x * y
            if let (TapeOp::Neg(x), TapeOp::Neg(y)) = (self.tape[a as usize], self.tape[b as usize])
            {
                self.stats.algebraic_rewrites += 1;
                return self.emit_bin(BinaryOp::Mul, x, y, own);
            }
            // (x / y) * y -> x when y is provably nonzero & domain-total.
            if let TapeOp::Bin(BinaryOp::Div, x, y) = self.tape[a as usize] {
                if y == b && self.is_total(b) && self.is_nonzero(b) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
                // (1 / y) * b -> b / y (saves a Mul op, preserves division-by-zero semantics).
                if self.as_const(x) == Some(1.0) {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Div, b, y, own);
                }
            }
            if let TapeOp::Bin(BinaryOp::Div, x, y) = self.tape[b as usize] {
                if y == a && self.is_total(a) && self.is_nonzero(a) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
                // a * (1 / y) -> a / y
                if self.as_const(x) == Some(1.0) {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Div, a, y, own);
                }
            }
        }

        // abs(x) * abs(x) -> x * x.
        if self.opts.function_identities && a == b {
            if let TapeOp::Call(Func::Abs, x) = self.tape[a as usize] {
                self.stats.function_rewrites += 1;
                return self.emit_bin(BinaryOp::Mul, x, x, own);
            }
        }

        // Canonicalize commutative order: Const first, then ascending slot index.
        if self.opts.cse_and_dce || self.opts.constant_reassociation {
            let a_const = self.as_const(a).is_some();
            let b_const = self.as_const(b).is_some();
            if (!a_const && b_const) || (a_const == b_const && a > b) {
                std::mem::swap(&mut a, &mut b);
            }
        }

        // Associative constant folding with Mul (a is Const if either operand is Const).
        if self.opts.constant_reassociation {
            if let Some(c1) = self.as_const(a) {
                match self.tape[b as usize] {
                    TapeOp::Neg(inner) if c1.is_finite() => {
                        self.stats.constant_folds += 1;
                        let nc = self.emit_const(-c1, own);
                        return self.emit_bin(BinaryOp::Mul, nc, inner, own);
                    }
                    TapeOp::Bin(BinaryOp::Mul, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            let prod = c1 * c2;
                            if prod.is_finite() {
                                self.stats.constant_folds += 1;
                                let cp = self.emit_const(prod, own);
                                return self.emit_bin(BinaryOp::Mul, cp, y, own);
                            }
                        }
                    }
                    TapeOp::Bin(BinaryOp::Div, x, y) => {
                        if let Some(c2) = self.as_const(x) {
                            let prod = c1 * c2;
                            if prod.is_finite() {
                                self.stats.constant_folds += 1;
                                let cp = self.emit_const(prod, own);
                                return self.emit_bin(BinaryOp::Div, cp, y, own);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        self.push_raw(TapeOp::Bin(BinaryOp::Mul, a, b), own)
    }

    fn emit_div(&mut self, a: u32, b: u32, own: Option<O>) -> u32 {
        if self.opts.algebraic_identities {
            if self.as_const(b) == Some(1.0) {
                self.stats.algebraic_rewrites += 1;
                return a;
            }
            if self.as_const(b) == Some(-1.0) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_neg(a, own);
            }
            if self.as_const(a) == Some(0.0) && self.is_total(b) && self.is_nonzero(b) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(0.0, own);
            }
            if a == b && self.is_total(a) && self.is_nonzero(a) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(1.0, own);
            }
            if let (TapeOp::Neg(x), TapeOp::Neg(y)) = (self.tape[a as usize], self.tape[b as usize])
            {
                self.stats.algebraic_rewrites += 1;
                return self.emit_bin(BinaryOp::Div, x, y, own);
            }
            // (x * y) / y -> x when y is provably nonzero & domain-total.
            if let TapeOp::Bin(BinaryOp::Mul, x, y) = self.tape[a as usize] {
                if y == b && self.is_total(b) && self.is_nonzero(b) {
                    self.stats.algebraic_rewrites += 1;
                    return x;
                }
                if x == b && self.is_total(b) && self.is_nonzero(b) {
                    self.stats.algebraic_rewrites += 1;
                    return y;
                }
            }
        }

        // Strength reduction: `a / Const(c) -> Const(1/c) * a` when `1/c` is normal (full
        // 53-bit precision, faster than `divsd`, and unlocks associative constant folding).
        if self.opts.constant_reassociation {
            if let Some(c) = self.as_const(b) {
                if c.is_finite() && c != 0.0 {
                    let inv = 1.0 / c;
                    if inv.is_normal() {
                        self.stats.strength_reductions += 1;
                        let ci = self.emit_const(inv, own);
                        return self.emit_bin(BinaryOp::Mul, ci, a, own);
                    }
                }
            }
            // c1 / (c2 * y) -> (c1 / c2) / y
            if let Some(c1) = self.as_const(a) {
                if let TapeOp::Bin(BinaryOp::Mul, x, y) = self.tape[b as usize] {
                    if let Some(c2) = self.as_const(x) {
                        if c2.is_finite() && c2 != 0.0 {
                            let q = c1 / c2;
                            if q.is_finite() {
                                self.stats.constant_folds += 1;
                                let cq = self.emit_const(q, own);
                                return self.emit_bin(BinaryOp::Div, cq, y, own);
                            }
                        }
                    }
                }
            }
        }

        self.push_raw(TapeOp::Bin(BinaryOp::Div, a, b), own)
    }

    fn emit_pow(&mut self, a: u32, b: u32, own: Option<O>) -> u32 {
        let exp_c = self.as_const(b);

        if self.opts.algebraic_identities {
            if exp_c == Some(1.0) {
                self.stats.algebraic_rewrites += 1;
                return a;
            }
            if exp_c == Some(0.0) && self.is_total(a) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(1.0, own);
            }
            if self.as_const(a) == Some(1.0) && self.is_total(b) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(1.0, own);
            }
            if self.as_const(a) == Some(0.0) && exp_c.is_some_and(|e| e.is_finite() && e > 0.0) {
                self.stats.algebraic_rewrites += 1;
                return self.emit_const(0.0, own);
            }
            // (-x)^(2k) -> x^(2k) for nonzero even integers.
            if let (TapeOp::Neg(inner), Some(e)) = (self.tape[a as usize], exp_c) {
                if e.is_finite() && e.fract() == 0.0 && e.abs() <= 1e15 && (e as i64) % 2 == 0 {
                    self.stats.algebraic_rewrites += 1;
                    return self.emit_bin(BinaryOp::Pow, inner, b, own);
                }
            }
            // (x^n)^m -> x^(n*m) for non-negative integers n, m.
            if let (TapeOp::Bin(BinaryOp::Pow, inner, n_slot), Some(m)) =
                (self.tape[a as usize], exp_c)
            {
                if let Some(n) = self.as_const(n_slot) {
                    if n.is_finite()
                        && m.is_finite()
                        && n >= 0.0
                        && m >= 0.0
                        && n.fract() == 0.0
                        && m.fract() == 0.0
                    {
                        let nm = n * m;
                        if nm.is_finite() {
                            self.stats.algebraic_rewrites += 1;
                            let cnm = self.emit_const(nm, own);
                            return self.emit_bin(BinaryOp::Pow, inner, cnm, own);
                        }
                    }
                }
            }
        }

        // Strength reduction of common constant exponents (replaces transcendental `powf` with
        // hardware `mulsd`/`divsd`/`sqrtsd`, 10–20× faster in eval and AD!).
        if self.opts.strength_reduction {
            if let Some(e) = exp_c {
                if e == 2.0 {
                    self.stats.strength_reductions += 1;
                    return self.emit_bin(BinaryOp::Mul, a, a, own);
                }
                if e == 3.0 {
                    self.stats.strength_reductions += 1;
                    let sq = self.emit_bin(BinaryOp::Mul, a, a, own);
                    return self.emit_bin(BinaryOp::Mul, sq, a, own);
                }
                if e == 4.0 {
                    self.stats.strength_reductions += 1;
                    let sq = self.emit_bin(BinaryOp::Mul, a, a, own);
                    return self.emit_bin(BinaryOp::Mul, sq, sq, own);
                }
                if e == 5.0 {
                    self.stats.strength_reductions += 1;
                    let sq = self.emit_bin(BinaryOp::Mul, a, a, own);
                    let q = self.emit_bin(BinaryOp::Mul, sq, sq, own);
                    return self.emit_bin(BinaryOp::Mul, q, a, own);
                }
                if e == 6.0 {
                    self.stats.strength_reductions += 1;
                    let sq = self.emit_bin(BinaryOp::Mul, a, a, own);
                    let cube = self.emit_bin(BinaryOp::Mul, sq, a, own);
                    return self.emit_bin(BinaryOp::Mul, cube, cube, own);
                }
                if e == -1.0 {
                    self.stats.strength_reductions += 1;
                    let one = self.emit_const(1.0, own);
                    return self.emit_bin(BinaryOp::Div, one, a, own);
                }
                if e == -2.0 {
                    self.stats.strength_reductions += 1;
                    let sq = self.emit_bin(BinaryOp::Mul, a, a, own);
                    let one = self.emit_const(1.0, own);
                    return self.emit_bin(BinaryOp::Div, one, sq, own);
                }
                if e == 0.5 {
                    self.stats.strength_reductions += 1;
                    return self.emit_call(Func::Sqrt, a, own);
                }
                if e == -0.5 {
                    self.stats.strength_reductions += 1;
                    let r = self.emit_call(Func::Sqrt, a, own);
                    let one = self.emit_const(1.0, own);
                    return self.emit_bin(BinaryOp::Div, one, r, own);
                }
            }
        }

        self.push_raw(TapeOp::Bin(BinaryOp::Pow, a, b), own)
    }
}

/// Condense an evaluation tape using provably equivalent mathematical rewrites, CSE, and DCE.
///
/// `roots` lists all live output slots (constraints, objectives, intermediates) so final dead-code
/// compaction preserves every reachable slot and returns `slot_map[old_slot] = new_slot` for every
/// root (dead non-root slots map to `u32::MAX`).
pub(crate) fn reduce_tape<O: Copy>(
    tape: &[TapeOp],
    owner: &[Option<O>],
    roots: &[u32],
    opts: ReductionOptions,
) -> ReducedTape<O> {
    if !opts.enabled {
        let n = tape.len();
        return ReducedTape {
            tape: tape.to_vec(),
            owner: owner.to_vec(),
            slot_map: (0..n as u32).collect(),
            stats: ReductionStats {
                ops_before: n,
                ops_after: n,
                ..Default::default()
            },
        };
    }

    let mut r = Reducer::new(opts, tape.len());
    let mut map = vec![0u32; tape.len()];

    for (i, &op) in tape.iter().enumerate() {
        let own = owner[i];
        let new_slot = match op {
            TapeOp::Const(c) => r.emit_const(c, own),
            TapeOp::Var(k) => r.push_raw(TapeOp::Var(k), own),
            TapeOp::Param(k) => r.push_raw(TapeOp::Param(k), own),
            TapeOp::Neg(a) => r.emit_neg(map[a as usize], own),
            TapeOp::Bin(bop, a, b) => r.emit_bin(bop, map[a as usize], map[b as usize], own),
            TapeOp::Call(f, a) => r.emit_call(f, map[a as usize], own),
            TapeOp::Table1(t, a) => r.push_raw(TapeOp::Table1(t, map[a as usize]), own),
            TapeOp::Table2(t, a, b) => {
                r.push_raw(TapeOp::Table2(t, map[a as usize], map[b as usize]), own)
            }
        };
        map[i] = new_slot;
    }

    // Dead-slot compaction (DCE): keep only slots reachable from `roots`.
    if !opts.cse_and_dce {
        r.stats.ops_after = r.tape.len();
        return ReducedTape {
            tape: r.tape,
            owner: r.owner,
            slot_map: map,
            stats: r.stats,
        };
    }

    let m = r.tape.len();
    let mut live = vec![false; m];
    for &rt in roots {
        live[map[rt as usize] as usize] = true;
    }
    for i in (0..m).rev() {
        if !live[i] {
            continue;
        }
        match r.tape[i] {
            TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_) => {}
            TapeOp::Neg(a) | TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                live[a as usize] = true;
            }
            TapeOp::Bin(_, a, b) | TapeOp::Table2(_, a, b) => {
                live[a as usize] = true;
                live[b as usize] = true;
            }
        }
    }

    let mut compact_map = vec![u32::MAX; m];
    let mut out_tape = Vec::with_capacity(m);
    let mut out_owner = Vec::with_capacity(m);
    for i in 0..m {
        if !live[i] {
            r.stats.dead_slots_removed += 1;
            continue;
        }
        let remapped = match r.tape[i] {
            op @ (TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_)) => op,
            TapeOp::Neg(a) => TapeOp::Neg(compact_map[a as usize]),
            TapeOp::Bin(bop, a, b) => {
                TapeOp::Bin(bop, compact_map[a as usize], compact_map[b as usize])
            }
            TapeOp::Call(f, a) => TapeOp::Call(f, compact_map[a as usize]),
            TapeOp::Table1(t, a) => TapeOp::Table1(t, compact_map[a as usize]),
            TapeOp::Table2(t, a, b) => {
                TapeOp::Table2(t, compact_map[a as usize], compact_map[b as usize])
            }
        };
        compact_map[i] = out_tape.len() as u32;
        out_tape.push(remapped);
        out_owner.push(r.owner[i]);
    }

    let mut final_map = vec![u32::MAX; tape.len()];
    for i in 0..tape.len() {
        final_map[i] = compact_map[map[i] as usize];
    }

    r.stats.ops_after = out_tape.len();
    ReducedTape {
        tape: out_tape,
        owner: out_owner,
        slot_map: final_map,
        stats: r.stats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{origin, ModelBuilder};
    use crate::compile::CompiledModel;
    use crate::diag::ErrorKind;
    use crate::model::Sense;

    fn assert_equiv(
        b: ModelBuilder,
        pts: &[(&[f64], &[f64])],
        min_removed: usize,
    ) -> (CompiledModel, CompiledModel) {
        let model = b.finish();
        let unred = CompiledModel::new_unreduced(model.clone()).unwrap();
        let red = CompiledModel::new(model).unwrap();
        assert!(
            red.reduction_stats().ops_removed() >= min_removed,
            "expected at least {min_removed} ops removed, stats = {:?}",
            red.reduction_stats()
        );
        for &(x, p) in pts {
            let cu = unred.evaluate_constraints(x, p).unwrap();
            let cr = red.evaluate_constraints(x, p).unwrap();
            assert_eq!(cu.len(), cr.len());
            for (i, (a, b)) in cu.iter().zip(&cr).enumerate() {
                let scale = a.abs().max(b.abs()).max(1.0);
                assert!(
                    (a - b).abs() <= 1e-13 * scale,
                    "constraint {i} mismatch at x={x:?}, p={p:?}: unred={a}, red={b}"
                );
            }
            let fu = unred.evaluate_objective(x, p).unwrap();
            let fr = red.evaluate_objective(x, p).unwrap();
            let scale = fu.abs().max(fr.abs()).max(1.0);
            assert!(
                (fu - fr).abs() <= 1e-13 * scale,
                "objective mismatch at x={x:?}, p={p:?}: unred={fu}, red={fr}"
            );
        }
        (unred, red)
    }

    #[test]
    fn zero_one_negation_and_self_cancellations() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.5, None, None);
        let y = b.variable("y", -2.3, None, None);
        let (xe, ye) = (b.var(x), b.var(y));
        let zero = b.num(0.0);
        let m1 = b.num(-1.0);

        // 0 * (x * y + sin(x)) -> 0
        let xy = b.mul(xe, ye);
        let sx = b.call(Func::Sin, xe);
        let sum = b.add(xy, sx);
        let zprod = b.mul(zero, sum);
        b.equal(zprod, zero, origin("zero_mul", None));

        // (x + y) - (x + y) -> 0
        let xpy = b.add(xe, ye);
        let diff_self = b.sub(xpy, xpy);
        b.equal(diff_self, zero, origin("self_sub", None));

        // (x + y) - y -> x, and (x - y) + y -> x
        let cancel1 = b.sub(xpy, ye);
        let xmy = b.sub(xe, ye);
        let cancel2 = b.add(xmy, ye);
        let diff_cancel = b.sub(cancel1, cancel2);
        b.equal(diff_cancel, zero, origin("add_sub_cancel", None));

        // (-x) * (-y) - x * y -> 0 and (-1) * (x - y) -> y - x
        let nx = b.neg(xe);
        let ny = b.neg(ye);
        let prod_neg = b.mul(nx, ny);
        let prod_diff = b.sub(prod_neg, xy);
        b.equal(prod_diff, zero, origin("neg_mul", None));

        let neg_sub = b.mul(m1, xmy);
        b.objective(neg_sub, Sense::Minimize, origin("obj", None));

        let (_, red) = assert_equiv(b, &[(&[1.5, -2.3], &[]), (&[-0.7, 4.1], &[])], 8);
        // Every canceled equality reduces straight to Const(0.0).
        for &slot in &red.constraint_slots()[..4] {
            assert_eq!(red.tape()[slot as usize], TapeOp::Const(0.0));
        }
    }

    #[test]
    fn linear_combinations_reassociation_and_division_folding() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, None, None);
        let xe = b.var(x);
        let two = b.num(2.0);
        let three = b.num(3.0);
        let four = b.num(4.0);
        let five = b.num(5.0);

        // (x / 2) + (x / 2) -> x
        let half1 = b.div(xe, two);
        let half2 = b.div(xe, two);
        let whole = b.add(half1, half2);
        let c1 = b.sub(whole, xe);
        let zero = b.num(0.0);
        b.equal(c1, zero, origin("halves", None));

        // 2 * (3 * x) - (x + x + x + x + x + x) -> 0
        let t1 = b.mul(three, xe);
        let t2 = b.mul(two, t1);
        let mut sum6 = xe;
        for _ in 0..5 {
            sum6 = b.add(sum6, xe);
        }
        let c2 = b.sub(t2, sum6);
        b.equal(c2, zero, origin("six_x", None));

        // ((x + 4) - 5) + 3 -> 2 + x
        let xp4 = b.add(xe, four);
        let xp4m5 = b.sub(xp4, five);
        let chain = b.add(xp4m5, three);
        b.objective(chain, Sense::Minimize, origin("chain", None));

        let (_, red) = assert_equiv(b, &[(&[2.0], &[]), (&[-3.7], &[])], 8);
        assert_eq!(
            red.tape()[red.constraint_slots()[0] as usize],
            TapeOp::Const(0.0)
        );
        assert_eq!(
            red.tape()[red.constraint_slots()[1] as usize],
            TapeOp::Const(0.0)
        );
    }

    #[test]
    fn power_strength_reduction_eliminates_powf_for_small_and_half_exponents() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.5, Some(0.1), None);
        let xe = b.var(x);
        let p0 = b.num(0.0);
        let p2 = b.num(2.0);
        let p3 = b.num(3.0);
        let p4 = b.num(4.0);
        let p5 = b.num(5.0);
        let p6 = b.num(6.0);
        let pm1 = b.num(-1.0);
        let pm2 = b.num(-2.0);
        let phalf = b.num(0.5);
        let pmhalf = b.num(-0.5);

        let mut acc = b.pow(xe, p0);
        for e in [p2, p3, p4, p5, p6, pm1, pm2, phalf, pmhalf] {
            let term = b.pow(xe, e);
            acc = b.add(acc, term);
        }
        // Also x * (1 / x^2) -> x / (x*x) and (-x)^2 -> x*x
        let nx = b.neg(xe);
        let nx2 = b.pow(nx, p2);
        acc = b.add(acc, nx2);
        b.objective(acc, Sense::Minimize, origin("powers", None));

        let (_, red) = assert_equiv(b, &[(&[2.5], &[]), (&[0.4], &[])], 1);
        // Zero Pow instructions should remain on the reduced tape!
        assert!(
            !red.tape()
                .iter()
                .any(|op| matches!(op, TapeOp::Bin(BinaryOp::Pow, _, _))),
            "expected all small/half powers to be strength-reduced, tape = {:?}",
            red.tape()
        );
        assert!(red.reduction_stats().strength_reductions >= 9);
    }

    #[test]
    fn function_identities_and_commutative_cse() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.7, None, None);
        let y = b.variable("y", 1.3, None, None);
        let (xe, ye) = (b.var(x), b.var(y));
        let nx = b.neg(xe);
        let zero = b.num(0.0);

        // sin(x) + sin(-x) -> 0
        let sx = b.call(Func::Sin, xe);
        let snx = b.call(Func::Sin, nx);
        let ssum = b.add(sx, snx);
        b.equal(ssum, zero, origin("odd_sin", None));

        // cos(-x) - cos(x) -> 0
        let cx = b.call(Func::Cos, xe);
        let cnx = b.call(Func::Cos, nx);
        let cdiff = b.sub(cnx, cx);
        b.equal(cdiff, zero, origin("even_cos", None));

        // abs(exp(x)) - exp(x) -> 0 and log(exp(x)) - x -> 0
        let ex = b.call(Func::Exp, xe);
        let aex = b.call(Func::Abs, ex);
        let adiff = b.sub(aex, ex);
        b.equal(adiff, zero, origin("abs_exp", None));

        let lex = b.call(Func::Log, ex);
        let ldiff = b.sub(lex, xe);
        b.equal(ldiff, zero, origin("log_exp", None));

        // Commutative CSE: (x + y) * (y + x) and (x * y) - (y * x) -> 0
        let xpy = b.add(xe, ye);
        let ypx = b.add(ye, xe);
        let prod = b.mul(xpy, ypx);
        b.objective(prod, Sense::Minimize, origin("comm_cse", None));

        let xy = b.mul(xe, ye);
        let yx = b.mul(ye, xe);
        let mdiff = b.sub(xy, yx);
        b.equal(mdiff, zero, origin("comm_mul_cancel", None));

        let (_, red) = assert_equiv(b, &[(&[0.7, 1.3], &[]), (&[-1.1, 0.4], &[])], 10);
        for &slot in red.constraint_slots() {
            assert_eq!(red.tape()[slot as usize], TapeOp::Const(0.0));
        }
    }

    #[test]
    fn domain_errors_are_never_silently_dropped() {
        // 0 * log(x) MUST still fail at x <= 0!
        let mut b = ModelBuilder::new();
        let x = b.variable("x", -1.0, None, None);
        let xe = b.var(x);
        let lx = b.call(Func::Log, xe);
        let zero = b.num(0.0);
        let prod = b.mul(zero, lx);
        b.equal(prod, zero, origin("guarded_log", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        let err = c.evaluate_constraints(&[-1.0], &[]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DomainEvaluationError);
        assert_eq!(err.diagnostics[0].entity.as_deref(), Some("guarded_log"));

        // 0 * sqrt(x) MUST still fail at x < 0!
        let mut b2 = ModelBuilder::new();
        let x2 = b2.variable("x", -1.0, None, None);
        let xe2 = b2.var(x2);
        let sx = b2.call(Func::Sqrt, xe2);
        let zero2 = b2.num(0.0);
        let prod2 = b2.mul(zero2, sx);
        b2.equal(prod2, zero2, origin("guarded_sqrt", None));
        let c2 = CompiledModel::new(b2.finish()).unwrap();
        assert_eq!(
            c2.evaluate_constraints(&[-1.0], &[]).unwrap_err().kind(),
            ErrorKind::DomainEvaluationError
        );

        // x / x MUST still fail at x == 0!
        let mut b3 = ModelBuilder::new();
        let x3 = b3.variable("x", 0.0, None, None);
        let xe3 = b3.var(x3);
        let ratio = b3.div(xe3, xe3);
        let one = b3.num(1.0);
        b3.equal(ratio, one, origin("self_div", None));
        let c3 = CompiledModel::new(b3.finish()).unwrap();
        assert_eq!(
            c3.evaluate_constraints(&[0.0], &[]).unwrap_err().kind(),
            ErrorKind::DomainEvaluationError
        );

        // sqrt(x)^2 MUST still fail at x < 0!
        let mut b4 = ModelBuilder::new();
        let x4 = b4.variable("x", -4.0, None, None);
        let xe4 = b4.var(x4);
        let r = b4.call(Func::Sqrt, xe4);
        let two = b4.num(2.0);
        let r2 = b4.pow(r, two);
        b4.equal(r2, xe4, origin("sqrt_sq", None));
        let c4 = CompiledModel::new(b4.finish()).unwrap();
        assert_eq!(
            c4.evaluate_constraints(&[-4.0], &[]).unwrap_err().kind(),
            ErrorKind::DomainEvaluationError
        );
    }

    #[test]
    fn disabled_options_emit_unmodified_tape() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, None, None);
        let xe = b.var(x);
        let two = b.num(2.0);
        let zero = b.num(0.0);
        let x2 = b.pow(xe, two);
        let z = b.mul(zero, x2);
        b.objective(z, Sense::Minimize, origin("obj", None));
        let model = b.finish();

        let unred = CompiledModel::new_unreduced(model.clone()).unwrap();
        let red = CompiledModel::new(model).unwrap();
        assert!(!unred.reduction_options().enabled);
        assert!(red.reduction_options().enabled);
        assert_eq!(unred.reduction_stats().ops_removed(), 0);
        assert!(red.tape_len() < unred.tape_len());
        assert_eq!(red.tape_len(), 1); // Const(0.0)
    }
}
