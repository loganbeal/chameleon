//! # gekko-rs-autodiff
//!
//! Automatic differentiation over the evaluation tape of a [`CompiledModel`] (spec §6,
//! numerical spec `docs/numerical/automatic-differentiation.md`).
//!
//! | Quantity | Method | Cost |
//! |---|---|---|
//! | Objective gradient | one reverse sweep | O(tape) |
//! | Jacobian values (CSR) | one reverse sweep per row, restricted to that row's sub-graph | O(Σ row sub-graph sizes) |
//! | Jacobian-vector product | one forward tangent sweep | O(tape) |
//! | Vector-Jacobian product | one reverse sweep | O(tape) |
//! | Lagrangian Hessian-vector product | forward-over-reverse (tangent sweep + second-order adjoint sweep) | O(tape) |
//! | Lagrangian Hessian values (lower CSR) | one HVP per color of a distance-2 or star column coloring (fewer colors wins), direct recovery | O(colors · tape) |
//!
//! Sparsity patterns are structural, computed once in [`DiffModel::new`], and never rebuilt
//! during evaluation. Value arrays follow the patterns' stable nnz order.
//!
//! References: A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM 2008
//! (forward/reverse modes ch. 3–4, second-order adjoints ch. 5); A. H. Gebremedhin, F. Manne,
//! A. Pothen, "What color is your Jacobian?", SIAM Review 47(4), 2005 (distance-2 coloring for
//! direct Hessian recovery, and star coloring, §4.2 and Algorithm 4.1 there).
//!
//! Domain policy: any non-finite local derivative on a path that depends on the variables is a
//! [`gekko_rs_core::ErrorKind::DomainEvaluationError`]; nothing is clamped or zeroed. The only
//! convention is `abs'(0) = 0` (assumption A-9).
//!
//! This crate must never depend on GEKKO or Python.

#![allow(clippy::result_large_err)] // ModelError is the cold error path, as in gekko-rs-gekko.

mod coloring;
pub mod local;
pub mod pattern;

use std::collections::BTreeSet;

use gekko_rs_core::compile::{CompiledModel, TapeOp, Workspace};
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::model::Sense;
use gekko_rs_core::BinaryOp;

pub use pattern::CsrPattern;

/// Scratch memory for derivative evaluations; create with [`DiffModel::workspace`].
#[derive(Clone, Debug, Default)]
pub struct AdWorkspace {
    eval: Workspace,
    /// The `(x, p)` (as bit patterns) whose forward sweep `eval` holds, so that the value,
    /// gradient, Jacobian and Hessian at one point share one sweep (review R-08). Cleared when
    /// a sweep fails.
    swept_x: Vec<u64>,
    swept_p: Vec<u64>,
    swept: bool,
    sweeps: usize,
    /// Local partials `(∂v/∂a, ∂v/∂b)` of every variable-dependent slot at the swept point,
    /// unchecked (review R-10); valid while `part_ok`.
    part: Vec<(f64, f64)>,
    part_ok: bool,
    /// Second-order locals at the swept point (see [`DiffModel::fill_second_order`]); valid
    /// while `part2_ok`.
    part2: Vec<[f64; 3]>,
    part2_ok: bool,
    tan: Vec<f64>,
    tan2: Vec<f64>,
    adj: Vec<f64>,
    adj_t: Vec<f64>,
    adj_t2: Vec<f64>,
    dir: Vec<f64>,
    hv: Vec<f64>,
}

impl AdWorkspace {
    /// Forward sweeps run in this workspace (diagnostics; sweeps skipped because the workspace
    /// already held the sweep at the same point are not counted).
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
}

/// A compiled model plus everything needed to differentiate it.
#[derive(Clone, Debug)]
pub struct DiffModel {
    model: CompiledModel,
    /// `dep[s]`: slot `s` depends on at least one variable.
    dep: Vec<bool>,
    /// `(slot, variable index)` for every variable leaf on the tape.
    var_slots: Vec<(u32, u32)>,
    jac: CsrPattern,
    /// Per constraint row: its sub-graph slots in decreasing order (flattened).
    row_nodes: Vec<u32>,
    row_nodes_ptr: Vec<usize>,
    /// Per constraint row: `(variable slot, nnz index)` pairs (flattened).
    row_vars: Vec<(u32, u32)>,
    row_vars_ptr: Vec<usize>,
    /// Variable-dependent tape slots reachable from constraints, in ascending topological order.
    live_con_nodes: Vec<u32>,
    /// CPR column coloring seeds for compressed forward-mode Jacobian evaluation.
    jac_color_cols: Vec<Vec<u32>>,
    /// Per Jacobian color: `(jac nnz index, constraint row)` pairs.
    jac_color_nnz: Vec<Vec<(u32, u32)>>,
    /// True when CPR forward-mode coloring visits fewer tape ops than per-row reverse mode
    /// (typically when constraints share nonlinear intermediates).
    use_forward_jac: bool,
    /// Intermediate Jacobian pattern `dw/dx` (rows = intermediates, columns = variables).
    inter_jac: CsrPattern,
    /// Per intermediate row: its sub-graph slots in decreasing order (flattened).
    inter_row_nodes: Vec<u32>,
    inter_row_nodes_ptr: Vec<usize>,
    /// Per intermediate row: `(variable slot, nnz index)` pairs (flattened).
    inter_row_vars: Vec<(u32, u32)>,
    inter_row_vars_ptr: Vec<usize>,
    hess: CsrPattern,
    /// Columns grouped by color (see the `coloring` module).
    color_cols: Vec<Vec<u32>>,
    /// Per color: `(lower-triangle nnz index, HVP row that holds it)`.
    color_nnz: Vec<Vec<(u32, u32)>>,
    /// True iff every constraint expression has polynomial degree ≤ 1 in the variables (constant
    /// Jacobian for fixed parameters).
    linear_constraints: bool,
    /// True iff every objective expression has polynomial degree ≤ 2 in the variables (constant
    /// objective Hessian for fixed parameters).
    quadratic_objective: bool,
}

fn children(op: &TapeOp) -> (Option<u32>, Option<u32>) {
    match *op {
        TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_) => (None, None),
        TapeOp::Neg(a) | TapeOp::Call(_, a) | TapeOp::Table1(_, a) => (Some(a), None),
        TapeOp::Bin(_, a, b) | TapeOp::Table2(_, a, b) => (Some(a), Some(b)),
    }
}

/// Operands of `op` whose variable sets the Hessian pattern needs.
fn hessian_operands(tape: &[TapeOp], op: &TapeOp, dep: &[bool]) -> Vec<u32> {
    match *op {
        TapeOp::Call(f, a) if !local::is_piecewise_linear(f) => vec![a],
        TapeOp::Table1(_, a) => vec![a],
        TapeOp::Bin(BinaryOp::Mul | BinaryOp::Div, a, b) | TapeOp::Table2(_, a, b) => vec![a, b],
        TapeOp::Bin(BinaryOp::Pow, a, b) => {
            if dep[b as usize] {
                vec![a, b]
            } else if matches!(tape[b as usize], TapeOp::Const(c) if c == 0.0 || c == 1.0) {
                vec![]
            } else {
                vec![a]
            }
        }
        _ => vec![],
    }
}

fn merge(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(a.len() + b.len());
    while i < a.len() || j < b.len() {
        let x = if j >= b.len() || (i < a.len() && a[i] < b[j]) {
            i += 1;
            a[i - 1]
        } else if i >= a.len() || b[j] < a[i] {
            j += 1;
            b[j - 1]
        } else {
            i += 1;
            j += 1;
            a[i - 1]
        };
        out.push(x);
    }
    out
}

impl DiffModel {
    /// Analyze `model`: dependency flags, Jacobian and Hessian sparsity, row sub-graphs and the
    /// Hessian coloring. All later evaluations reuse these structures.
    pub fn new(model: CompiledModel) -> Self {
        let tape = model.tape();
        let n = tape.len();
        let nvar = model.model().variables.len();

        // Dependency flags and variable leaves (one forward pass).
        let mut dep = vec![false; n];
        let mut var_slots = Vec::new();
        for (s, op) in tape.iter().enumerate() {
            dep[s] = match *op {
                TapeOp::Var(k) => {
                    var_slots.push((s as u32, k));
                    true
                }
                TapeOp::Const(_) | TapeOp::Param(_) => false,
                TapeOp::Neg(a) | TapeOp::Call(_, a) | TapeOp::Table1(_, a) => dep[a as usize],
                TapeOp::Bin(_, a, b) | TapeOp::Table2(_, a, b) => {
                    dep[a as usize] || dep[b as usize]
                }
            };
        }

        // Nodes reachable from constraints or objectives (the Lagrangian), and the nodes whose
        // variable sets are needed: constraint roots (Jacobian rows), intermediate roots
        // (intermediate Jacobian rows), and the operands of nonlinear nodes (Hessian pairs,
        // see the numerical spec §2). Unused intermediates are NOT marked `live` so they never
        // add spurious Hessian entries.
        let cons = model.constraint_slots().to_vec();
        let inters = model.intermediate_slots().to_vec();
        let mut live = vec![false; n];
        let mut live_con = vec![false; n];
        let mut needed = vec![false; n];
        for &s in &cons {
            live[s as usize] = true;
            live_con[s as usize] = true;
            needed[s as usize] = true;
        }
        for &s in &inters {
            needed[s as usize] = true;
        }
        for &(s, _) in model.objective_slots() {
            live[s as usize] = true;
        }
        for s in (0..n).rev() {
            if live_con[s] && dep[s] {
                let (a, b) = children(&tape[s]);
                for c in a.into_iter().chain(b) {
                    live_con[c as usize] = true;
                }
            }
            if !live[s] || !dep[s] {
                continue;
            }
            let op = &tape[s];
            let (a, b) = children(op);
            for c in a.into_iter().chain(b) {
                live[c as usize] = true;
            }
            for c in hessian_operands(tape, op, &dep) {
                needed[c as usize] = true;
            }
        }
        let live_con_nodes: Vec<u32> = (0..n)
            .filter(|&s| live_con[s] && dep[s])
            .map(|s| s as u32)
            .collect();

        // Variable sets of needed nodes only, in increasing slot order. Each set is collected by
        // a DFS that stops at needed descendants and reuses their sets, so a long sum costs
        // O(length) once instead of O(length²) for per-slot sets.
        let mut sets: Vec<Option<Vec<u32>>> = vec![None; n];
        let mut stamp = vec![usize::MAX; n];
        let mut vstamp = vec![usize::MAX; nvar];
        let mut stack = Vec::new();
        for s in 0..n {
            if !needed[s] || !dep[s] {
                if needed[s] {
                    sets[s] = Some(Vec::new());
                }
                continue;
            }
            let mut out = Vec::new();
            stack.push(s as u32);
            while let Some(t) = stack.pop() {
                let t = t as usize;
                if stamp[t] == s || !dep[t] {
                    continue;
                }
                stamp[t] = s;
                if t != s {
                    if let Some(set) = &sets[t] {
                        for &k in set {
                            if vstamp[k as usize] != s {
                                vstamp[k as usize] = s;
                                out.push(k);
                            }
                        }
                        continue;
                    }
                }
                let op = &tape[t];
                if let TapeOp::Var(k) = *op {
                    if vstamp[k as usize] != s {
                        vstamp[k as usize] = s;
                        out.push(k);
                    }
                }
                let (a, b) = children(op);
                stack.extend(a.into_iter().chain(b));
            }
            out.sort_unstable();
            sets[s] = Some(out);
        }
        let set = |k: u32| sets[k as usize].as_deref().unwrap_or(&[]);

        // Build per-row CSR pattern and sub-graph tables for a list of root slots.
        let mut build_row_jac = |roots: &[u32]| {
            stamp.iter_mut().for_each(|x| *x = usize::MAX);
            let mut r_nodes = Vec::new();
            let mut r_nodes_ptr = vec![0];
            let mut r_cols: Vec<Vec<u32>> = Vec::with_capacity(roots.len());
            let mut r_vars = Vec::new();
            let mut r_vars_ptr = vec![0];
            let mut col_pos = vec![u32::MAX; nvar];
            let mut nnz_base = 0usize;
            for (r, &root) in roots.iter().enumerate() {
                let cols = set(root).to_vec();
                let base = r_vars.len();
                let start = r_nodes.len();
                for (k, &c) in cols.iter().enumerate() {
                    col_pos[c as usize] = (nnz_base + k) as u32;
                }
                nnz_base += cols.len();
                stack.push(root);
                while let Some(s) = stack.pop() {
                    if stamp[s as usize] == r || !dep[s as usize] {
                        continue;
                    }
                    stamp[s as usize] = r;
                    r_nodes.push(s);
                    let op = &tape[s as usize];
                    if let TapeOp::Var(k) = *op {
                        r_vars.push((s, col_pos[k as usize]));
                    }
                    let (a, b) = children(op);
                    stack.extend(a.into_iter().chain(b));
                }
                r_nodes[start..].sort_unstable_by(|x, y| y.cmp(x));
                r_vars[base..].sort_unstable();
                r_nodes_ptr.push(r_nodes.len());
                r_vars_ptr.push(r_vars.len());
                r_cols.push(cols);
            }
            let pat = CsrPattern::from_rows(nvar, &r_cols);
            (pat, r_nodes, r_nodes_ptr, r_vars, r_vars_ptr)
        };

        let (jac, row_nodes, row_nodes_ptr, row_vars, row_vars_ptr) = build_row_jac(&cons);
        let (inter_jac, inter_row_nodes, inter_row_nodes_ptr, inter_row_vars, inter_row_vars_ptr) =
            build_row_jac(&inters);

        // CPR column coloring for compressed forward-mode Jacobian evaluation: eliminates
        // duplicated traversal of shared intermediates across rows when
        // `colors * live_con_nodes < sum_r |row_nodes[r]|`.
        let (jac_color_cols, jac_color_nnz) = coloring::jacobian_column_seeds(&jac);
        let forward_work = jac_color_cols.len().saturating_mul(live_con_nodes.len());
        let reverse_work = row_nodes.len();
        let use_forward_jac =
            !jac_color_cols.is_empty() && !live_con_nodes.is_empty() && forward_work < reverse_work;

        // Hessian pattern of the Lagrangian: pairs created at live nonlinear nodes.
        let mut pairs: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut add_pairs = |x: &[u32], y: &[u32]| {
            for &i in x {
                for &j in y {
                    pairs.insert((i.max(j), i.min(j)));
                }
            }
        };
        for s in 0..n {
            if !live[s] || !dep[s] {
                continue;
            }
            match tape[s] {
                TapeOp::Call(f, a) if !local::is_piecewise_linear(f) => add_pairs(set(a), set(a)),
                TapeOp::Table1(_, a) => add_pairs(set(a), set(a)),
                TapeOp::Table2(_, a, b) => {
                    let u = merge(set(a), set(b));
                    add_pairs(&u, &u);
                }
                TapeOp::Bin(BinaryOp::Mul, a, b) => add_pairs(set(a), set(b)),
                TapeOp::Bin(BinaryOp::Div, a, b) => {
                    add_pairs(set(a), set(b));
                    add_pairs(set(b), set(b));
                }
                TapeOp::Bin(BinaryOp::Pow, a, b) => {
                    if dep[b as usize] {
                        let u = merge(set(a), set(b));
                        add_pairs(&u, &u);
                    } else if !matches!(tape[b as usize], TapeOp::Const(c) if c == 0.0 || c == 1.0)
                    {
                        add_pairs(set(a), set(a));
                    }
                }
                _ => {}
            }
        }
        let mut hrows: Vec<Vec<u32>> = vec![Vec::new(); nvar];
        for &(i, j) in &pairs {
            hrows[i as usize].push(j); // BTreeSet order => columns ascending within a row
        }
        let hess = CsrPattern::from_rows(nvar, &hrows);

        // Hessian coloring for compressed evaluation: one HVP per color, every lower-triangle
        // entry read directly from one HVP (no substitution). Two candidates, the one with fewer
        // colors is kept (see `coloring`): the distance-2 coloring of the pattern, and a star
        // coloring, which needs far fewer colors when one variable couples with all others
        // (a free final time scales every collocation equation: arrowhead Hessian).
        let mut sym: Vec<Vec<u32>> = vec![Vec::new(); nvar];
        for &(i, j) in &pairs {
            sym[i as usize].push(j);
            if i != j {
                sym[j as usize].push(i);
            }
        }
        let (color_cols, color_nnz) = coloring::hessian_seeds(&hess, &sym);

        // Polynomial degree upper bound per tape slot (0 = constant in x, 1 = affine,
        // 2 = quadratic, 3 = higher-order / nonlinear) for constant-Jacobian and constant-Hessian
        // detection (LP/QP/DMC fast path).
        let mut deg = vec![0u8; n];
        for (s, op) in tape.iter().enumerate() {
            deg[s] = match *op {
                TapeOp::Const(_) | TapeOp::Param(_) => 0,
                TapeOp::Var(_) => 1,
                TapeOp::Neg(a) => deg[a as usize],
                TapeOp::Bin(BinaryOp::Add | BinaryOp::Sub, a, b) => {
                    deg[a as usize].max(deg[b as usize])
                }
                TapeOp::Bin(BinaryOp::Mul, a, b) => {
                    deg[a as usize].saturating_add(deg[b as usize]).min(3)
                }
                TapeOp::Bin(BinaryOp::Div, a, b) => {
                    if deg[b as usize] == 0 {
                        deg[a as usize]
                    } else {
                        3
                    }
                }
                TapeOp::Bin(BinaryOp::Pow, a, b) => {
                    if deg[a as usize] == 0 && deg[b as usize] == 0 {
                        0
                    } else if let TapeOp::Const(c) = tape[b as usize] {
                        if c == 0.0 {
                            0
                        } else if c == 1.0 {
                            deg[a as usize]
                        } else if c == 2.0 {
                            deg[a as usize].saturating_mul(2).min(3)
                        } else {
                            3
                        }
                    } else {
                        3
                    }
                }
                TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                    if deg[a as usize] == 0 {
                        0
                    } else {
                        3
                    }
                }
                TapeOp::Table2(_, a, b) => {
                    if deg[a as usize] == 0 && deg[b as usize] == 0 {
                        0
                    } else {
                        3
                    }
                }
            };
        }
        let linear_constraints = cons.iter().all(|&s| deg[s as usize] <= 1);
        let quadratic_objective = model
            .objective_slots()
            .iter()
            .all(|&(s, _)| deg[s as usize] <= 2);

        Self {
            model,
            dep,
            var_slots,
            jac,
            row_nodes,
            row_nodes_ptr,
            row_vars,
            row_vars_ptr,
            live_con_nodes,
            jac_color_cols,
            jac_color_nnz,
            use_forward_jac,
            inter_jac,
            inter_row_nodes,
            inter_row_nodes_ptr,
            inter_row_vars,
            inter_row_vars_ptr,
            hess,
            color_cols,
            color_nnz,
            linear_constraints,
            quadratic_objective,
        }
    }

    /// The compiled model (for plain evaluation).
    pub fn compiled(&self) -> &CompiledModel {
        &self.model
    }

    /// Constraint Jacobian pattern (rows = constraints, columns = variables).
    pub fn jacobian_pattern(&self) -> &CsrPattern {
        &self.jac
    }

    /// Intermediate Jacobian pattern `dw/dx` (rows = intermediates, columns = variables).
    pub fn intermediate_jacobian_pattern(&self) -> &CsrPattern {
        &self.inter_jac
    }

    /// True when [`DiffModel::jacobian_values`] uses CPR column-colored forward mode instead of
    /// per-row reverse mode (automatically chosen when shared intermediates make forward coloring
    /// visit fewer tape slots).
    pub fn jacobian_uses_forward_coloring(&self) -> bool {
        self.use_forward_jac
    }

    /// Number of CPR column colors for the constraint Jacobian.
    pub fn jacobian_colors(&self) -> usize {
        self.jac_color_cols.len()
    }

    /// Lower triangle (col ≤ row) of the Lagrangian Hessian pattern.
    pub fn hessian_pattern(&self) -> &CsrPattern {
        &self.hess
    }

    /// Number of Hessian-vector products used by [`DiffModel::hessian_values`].
    pub fn hessian_colors(&self) -> usize {
        self.color_cols.len()
    }

    /// True iff every constraint is affine in the variables (constant Jacobian).
    pub fn has_linear_constraints(&self) -> bool {
        self.linear_constraints
    }

    /// True iff every objective term is at most quadratic in the variables (constant Hessian).
    pub fn has_quadratic_objective(&self) -> bool {
        self.quadratic_objective
    }

    /// True iff the model is a quadratic or linear program (linear constraints + quadratic
    /// objective), so both Jacobian and Lagrangian Hessian are constant across iterations.
    pub fn is_qp(&self) -> bool {
        self.linear_constraints && self.quadratic_objective
    }

    /// Intermediate values at `(x, p)` into `out`, sharing the cached sweep in `ws`.
    pub fn evaluate_intermediates(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("intermediate output", out.len(), self.ninter())?;
        self.ensure_swept(x, p, ws)?;
        let v = ws.eval.values();
        for (o, &s) in out.iter_mut().zip(self.model.intermediate_slots()) {
            *o = v[s as usize];
        }
        Ok(())
    }

    /// Forward sweep at `(x, p)` into `ws`, skipped when `ws` already holds the sweep at exactly
    /// that point (bitwise equal inputs give bitwise equal slot values, so results are
    /// unchanged).
    fn ensure_swept(&self, x: &[f64], p: &[f64], ws: &mut AdWorkspace) -> Result<(), ModelError> {
        let same = |key: &[u64], v: &[f64]| {
            key.len() == v.len() && key.iter().zip(v).all(|(k, a)| *k == a.to_bits())
        };
        if ws.swept && same(&ws.swept_x, x) && same(&ws.swept_p, p) {
            return Ok(());
        }
        ws.swept = false;
        ws.part_ok = false;
        ws.part2_ok = false;
        ws.sweeps += 1;
        self.model.sweep(x, p, &mut ws.eval)?;
        ws.swept_x.clear();
        ws.swept_x.extend(x.iter().map(|v| v.to_bits()));
        ws.swept_p.clear();
        ws.swept_p.extend(p.iter().map(|v| v.to_bits()));
        ws.swept = true;
        Ok(())
    }

    /// Total objective value at `(x, p)` (as [`CompiledModel::evaluate_objective`]), sharing
    /// the sweep with the other evaluations at the same point.
    pub fn objective_value(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
    ) -> Result<f64, ModelError> {
        self.ensure_swept(x, p, ws)?;
        Ok(self.model.objective_from_values(ws.eval.values()))
    }

    /// Constraint residuals at `(x, p)` into `c` (as [`CompiledModel::evaluate_constraints`]),
    /// sharing the sweep with the other evaluations at the same point.
    pub fn constraint_values(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
        c: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("residual output", c.len(), self.ncon())?;
        self.ensure_swept(x, p, ws)?;
        self.model.constraints_from_values(ws.eval.values(), c);
        Ok(())
    }

    /// A workspace sized for this model.
    pub fn workspace(&self) -> AdWorkspace {
        let n = self.model.tape_len();
        let nv = self.model.model().variables.len();
        AdWorkspace {
            eval: self.model.workspace(),
            swept_x: Vec::new(),
            swept_p: Vec::new(),
            swept: false,
            sweeps: 0,
            part: Vec::new(),
            part_ok: false,
            part2: Vec::new(),
            part2_ok: false,
            tan: vec![0.0; n],
            tan2: Vec::new(),
            adj: vec![0.0; n],
            adj_t: vec![0.0; n],
            adj_t2: Vec::new(),
            dir: vec![0.0; nv],
            hv: vec![0.0; nv],
        }
    }

    fn nvar(&self) -> usize {
        self.model.model().variables.len()
    }

    fn ncon(&self) -> usize {
        self.model.constraint_slots().len()
    }

    fn ninter(&self) -> usize {
        self.model.intermediate_slots().len()
    }

    fn check_len(&self, what: &str, got: usize, want: usize) -> Result<(), ModelError> {
        if got != want {
            return Err(Diagnostic::new(
                ErrorKind::DimensionMismatch,
                format!("{what}: expected length {want}, got {got}"),
            )
            .into());
        }
        Ok(())
    }

    fn bad(&self, s: usize, what: &str, v: f64) -> ModelError {
        self.model.domain_error(
            s,
            format!(
                "non-finite derivative {v} of {what} at {}",
                self.describe(s)
            ),
        )
    }

    fn table(&self, t: u32) -> &gekko_rs_core::Table {
        &self.model.model().tables[t as usize]
    }

    fn table_name(&self, t: u32) -> String {
        format!("table{t}")
    }

    fn describe(&self, s: usize) -> String {
        match self.model.tape()[s] {
            TapeOp::Call(f, _) => format!("{}(...)", f.name()),
            TapeOp::Bin(op, _, _) => format!("operator '{}'", op.symbol()),
            TapeOp::Table1(t, _) | TapeOp::Table2(t, _, _) => {
                format!("{}(...)", self.table_name(t))
            }
            other => format!("{other:?}"),
        }
    }

    /// Local partials `(∂v/∂a, ∂v/∂b)` of slot `s`; a partial is reported as `None` when the
    /// operand does not depend on the variables (so it is never computed or checked).
    fn partials(&self, s: usize, v: &[f64]) -> Result<(f64, f64), ModelError> {
        if let TapeOp::Bin(BinaryOp::Pow, a, b) = self.model.tape()[s] {
            let x = v[a as usize];
            if self.dep[b as usize] && x <= 0.0 {
                return Err(self.model.domain_error(
                    s,
                    format!("derivative of a^b with respect to b needs a > 0 (a = {x})"),
                ));
            }
        }
        let (pa, pb) = self.raw_partials(s, v);
        if !pa.is_finite() {
            return Err(self.bad(s, "first operand", pa));
        }
        if !pb.is_finite() {
            return Err(self.bad(s, "second operand", pb));
        }
        Ok((pa, pb))
    }

    /// [`DiffModel::partials`] without the checks: a partial that `partials` rejects comes out
    /// non-finite here (NaN for `a^b` with `a ≤ 0` and a variable exponent).
    fn raw_partials(&self, s: usize, v: &[f64]) -> (f64, f64) {
        let dep = |k: u32| self.dep[k as usize];
        match self.model.tape()[s] {
            TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_) => (0.0, 0.0),
            TapeOp::Neg(_) => (-1.0, 0.0),
            TapeOp::Call(f, a) => (local::d1(f, v[a as usize], v[s]), 0.0),
            TapeOp::Table1(t, a) => (self.table(t).eval1(v[a as usize]).1, 0.0),
            TapeOp::Table2(t, a, b) => {
                let p = self.table(t).eval2(v[a as usize], v[b as usize]);
                (p.dx, p.dy)
            }
            TapeOp::Bin(op, a, b) => {
                let (x, y) = (v[a as usize], v[b as usize]);
                match op {
                    BinaryOp::Add => (1.0, 1.0),
                    BinaryOp::Sub => (1.0, -1.0),
                    BinaryOp::Mul => (y, x),
                    BinaryOp::Div => (1.0 / y, -v[s] / y),
                    BinaryOp::Pow => {
                        let pa = if dep(a) { pow_da(x, y) } else { 0.0 };
                        let pb = if !dep(b) {
                            0.0
                        } else if x <= 0.0 {
                            f64::NAN
                        } else {
                            v[s] * x.ln()
                        };
                        (pa, pb)
                    }
                }
            }
        }
    }

    /// Fill `ws.part` at the swept point once (review R-10: the gradient, the Jacobian and
    /// every Hessian color at one point share these instead of recomputing `exp`, `ln`, `powf`
    /// and table lookups).
    fn fill_partials(&self, ws: &mut AdWorkspace) {
        if ws.part_ok {
            return;
        }
        let v = ws.eval.values();
        ws.part.clear();
        ws.part.extend((0..v.len()).map(|s| {
            if self.dep[s] {
                self.raw_partials(s, v)
            } else {
                (0.0, 0.0)
            }
        }));
        ws.part_ok = true;
    }

    /// The cached partials of slot `s`; a non-finite one is recomputed by
    /// [`DiffModel::partials`] for its error, so errors arise only for slots actually visited,
    /// exactly as without the cache.
    #[inline]
    fn cached_partials(
        &self,
        s: usize,
        v: &[f64],
        part: &[(f64, f64)],
    ) -> Result<(f64, f64), ModelError> {
        let (pa, pb) = part[s];
        if pa.is_finite() && pb.is_finite() {
            Ok((pa, pb))
        } else {
            self.partials(s, v)
        }
    }

    /// Fill `ws.part2` at the swept point once: per slot, the point-only factors of the
    /// directional derivatives of its partials used by [`DiffModel::second_order_step`]
    /// (`Call`/`Table1`: `[f'', 0, 0]`; `Table2`: `[fxx, fxy, fyy]`; `a^b`:
    /// `[∂²/∂a², a^(b-1)(1 + b ln a), ln a]`). Unchecked; the step checks its results.
    fn fill_second_order(&self, ws: &mut AdWorkspace) {
        if ws.part2_ok {
            return;
        }
        let v = ws.eval.values();
        ws.part2.clear();
        ws.part2
            .extend((0..v.len()).map(|s| match self.model.tape()[s] {
                _ if !self.dep[s] => [0.0; 3],
                TapeOp::Call(f, a) => [local::d2(f, v[a as usize], v[s]), 0.0, 0.0],
                TapeOp::Table1(t, a) => [self.table(t).eval1(v[a as usize]).2, 0.0, 0.0],
                TapeOp::Table2(t, a, b) => {
                    let p = self.table(t).eval2(v[a as usize], v[b as usize]);
                    [p.dxx, p.dxy, p.dyy]
                }
                TapeOp::Bin(BinaryOp::Pow, a, b) => {
                    let (x, y) = (v[a as usize], v[b as usize]);
                    [pow_daa(x, y), x.powf(y - 1.0) * (1.0 + y * x.ln()), x.ln()]
                }
                _ => [0.0; 3],
            }));
        ws.part2_ok = true;
    }

    /// One first-order reverse step at slot `s` with adjoint `w`.
    fn reverse_step(
        &self,
        s: usize,
        w: f64,
        v: &[f64],
        part: &[(f64, f64)],
        adj: &mut [f64],
    ) -> Result<(), ModelError> {
        let (a, b) = children(&self.model.tape()[s]);
        if a.is_none() {
            return Ok(());
        }
        let (pa, pb) = self.cached_partials(s, v, part)?;
        if let Some(a) = a.filter(|&a| self.dep[a as usize]) {
            adj[a as usize] += w * pa;
        }
        if let Some(b) = b.filter(|&b| self.dep[b as usize]) {
            adj[b as usize] += w * pb;
        }
        Ok(())
    }

    /// Total objective value and its gradient (`out.len() == nvar`).
    pub fn objective_gradient(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<f64, ModelError> {
        self.check_len("gradient output", out.len(), self.nvar())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        let v = ws.eval.values();
        ws.adj.clear();
        ws.adj.resize(v.len(), 0.0);
        let mut f = 0.0;
        for &(s, sense) in self.model.objective_slots() {
            let w = sign(sense);
            f += w * v[s as usize];
            ws.adj[s as usize] += w;
        }
        for s in (0..v.len()).rev() {
            let w = ws.adj[s];
            if w != 0.0 && self.dep[s] {
                self.reverse_step(s, w, v, &ws.part, &mut ws.adj)?;
            }
        }
        self.gather(&ws.adj, out);
        Ok(f)
    }

    fn gather(&self, adj: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|o| *o = 0.0);
        for &(s, k) in &self.var_slots {
            out[k as usize] += adj[s as usize];
        }
    }

    /// Constraint residuals into `c` and Jacobian values in [`DiffModel::jacobian_pattern`]
    /// order into `jac`.
    ///
    /// Automatically chooses between per-row reverse mode and CPR column-colored forward mode
    /// (avoiding duplicated traversal of shared intermediates across rows).
    pub fn jacobian_values(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
        c: &mut [f64],
        jac: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("residual output", c.len(), self.ncon())?;
        self.check_len("Jacobian output", jac.len(), self.jac.nnz())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        if self.use_forward_jac {
            self.jacobian_values_forward(ws, c, jac)
        } else {
            self.jacobian_values_reverse(ws, c, jac)
        }
    }

    /// Constraint Jacobian via per-row reverse sweeps (always exact; used directly when fewer
    /// ops than CPR forward coloring, and exposed for cross-verification in tests).
    fn jacobian_values_reverse(
        &self,
        ws: &mut AdWorkspace,
        c: &mut [f64],
        jac: &mut [f64],
    ) -> Result<(), ModelError> {
        let v = ws.eval.values();
        ws.adj.clear();
        ws.adj.resize(v.len(), 0.0);
        for (r, &root) in self.model.constraint_slots().iter().enumerate() {
            c[r] = v[root as usize];
            let nodes = &self.row_nodes[self.row_nodes_ptr[r]..self.row_nodes_ptr[r + 1]];
            if nodes.is_empty() {
                continue;
            }
            ws.adj[root as usize] = 1.0;
            let mut res = Ok(());
            for &s in nodes {
                let w = ws.adj[s as usize];
                if w != 0.0 {
                    res = self.reverse_step(s as usize, w, v, &ws.part, &mut ws.adj);
                    if res.is_err() {
                        break;
                    }
                }
            }
            for &(s, k) in &self.row_vars[self.row_vars_ptr[r]..self.row_vars_ptr[r + 1]] {
                jac[k as usize] = ws.adj[s as usize];
            }
            for &s in nodes {
                ws.adj[s as usize] = 0.0;
            }
            res?;
        }
        Ok(())
    }

    /// Constraint Jacobian via CPR column-colored forward tangent sweeps over `live_con_nodes`,
    /// visiting every shared intermediate once per column color rather than once per row.
    fn jacobian_values_forward(
        &self,
        ws: &mut AdWorkspace,
        c: &mut [f64],
        jac: &mut [f64],
    ) -> Result<(), ModelError> {
        let v = ws.eval.values();
        let cons = self.model.constraint_slots();
        for (r, &root) in cons.iter().enumerate() {
            c[r] = v[root as usize];
        }
        let tape = self.model.tape();
        let nv = self.nvar();
        let mut dir = std::mem::take(&mut ws.dir);
        dir.clear();
        dir.resize(nv, 0.0);
        ws.tan.resize(v.len(), 0.0);
        let mut res = Ok(());
        for (cols, nnz) in self.jac_color_cols.iter().zip(&self.jac_color_nnz) {
            for &j in cols {
                dir[j as usize] = 1.0;
            }
            for &s_u32 in &self.live_con_nodes {
                let s = s_u32 as usize;
                let tv = match tape[s] {
                    TapeOp::Var(k) => Ok(dir[k as usize]),
                    TapeOp::Neg(a) => Ok(-ws.tan[a as usize]),
                    TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                        let ta = ws.tan[a as usize];
                        if ta == 0.0 {
                            Ok(0.0)
                        } else {
                            self.cached_partials(s, v, &ws.part).map(|(pa, _)| pa * ta)
                        }
                    }
                    TapeOp::Bin(_, a, b) | TapeOp::Table2(_, a, b) => {
                        let ta = if self.dep[a as usize] {
                            ws.tan[a as usize]
                        } else {
                            0.0
                        };
                        let tb = if self.dep[b as usize] {
                            ws.tan[b as usize]
                        } else {
                            0.0
                        };
                        if ta == 0.0 && tb == 0.0 {
                            Ok(0.0)
                        } else {
                            self.cached_partials(s, v, &ws.part)
                                .map(|(pa, pb)| pa * ta + pb * tb)
                        }
                    }
                    TapeOp::Const(_) | TapeOp::Param(_) => Ok(0.0),
                };
                match tv {
                    Ok(val) => ws.tan[s] = val,
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
            if res.is_ok() {
                for &(k, row) in nnz {
                    jac[k as usize] = ws.tan[cons[row as usize] as usize];
                }
            }
            for &j in cols {
                dir[j as usize] = 0.0;
            }
            if res.is_err() {
                break;
            }
        }
        ws.dir = dir;
        res
    }

    /// Intermediate values into `w` and their exact total sensitivities `dw/dx` in
    /// [`DiffModel::intermediate_jacobian_pattern`] order into `jac` (propagating the exact
    /// chain rule `(I − L)⁻¹ ∂φ/∂x` across chained explicit intermediates).
    pub fn intermediate_jacobian_values(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut AdWorkspace,
        w: &mut [f64],
        jac: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("intermediate output", w.len(), self.ninter())?;
        self.check_len(
            "intermediate Jacobian output",
            jac.len(),
            self.inter_jac.nnz(),
        )?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        let v = ws.eval.values();
        ws.adj.clear();
        ws.adj.resize(v.len(), 0.0);
        for (r, &root) in self.model.intermediate_slots().iter().enumerate() {
            w[r] = v[root as usize];
            let nodes =
                &self.inter_row_nodes[self.inter_row_nodes_ptr[r]..self.inter_row_nodes_ptr[r + 1]];
            if nodes.is_empty() {
                continue;
            }
            ws.adj[root as usize] = 1.0;
            let mut res = Ok(());
            for &s in nodes {
                let adj_s = ws.adj[s as usize];
                if adj_s != 0.0 {
                    res = self.reverse_step(s as usize, adj_s, v, &ws.part, &mut ws.adj);
                    if res.is_err() {
                        break;
                    }
                }
            }
            for &(s, k) in
                &self.inter_row_vars[self.inter_row_vars_ptr[r]..self.inter_row_vars_ptr[r + 1]]
            {
                jac[k as usize] = ws.adj[s as usize];
            }
            for &s in nodes {
                ws.adj[s as usize] = 0.0;
            }
            res?;
        }
        Ok(())
    }

    /// Directional sensitivity of all intermediates `(dw/dx) d` (`out.len() == ninter`) in a
    /// single forward tangent sweep.
    pub fn intermediate_jvp(
        &self,
        x: &[f64],
        p: &[f64],
        d: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("direction", d.len(), self.nvar())?;
        self.check_len("intermediate JVP output", out.len(), self.ninter())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.tangent_sweep(ws.eval.values(), &ws.part, d, &mut ws.tan)?;
        for (o, &s) in out.iter_mut().zip(self.model.intermediate_slots()) {
            *o = ws.tan[s as usize];
        }
        Ok(())
    }

    fn tangent_sweep(
        &self,
        v: &[f64],
        part: &[(f64, f64)],
        dir: &[f64],
        tan: &mut Vec<f64>,
    ) -> Result<(), ModelError> {
        tan.resize(v.len(), 0.0);
        for (s, op) in self.model.tape().iter().enumerate() {
            tan[s] = match *op {
                TapeOp::Const(_) | TapeOp::Param(_) => 0.0,
                TapeOp::Var(k) => dir[k as usize],
                _ if !self.dep[s] => 0.0,
                TapeOp::Neg(a) => -tan[a as usize],
                TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                    let ta = tan[a as usize];
                    if ta == 0.0 {
                        0.0
                    } else {
                        self.cached_partials(s, v, part)?.0 * ta
                    }
                }
                TapeOp::Bin(_, a, b) | TapeOp::Table2(_, a, b) => {
                    let (ta, tb) = (tan[a as usize], tan[b as usize]);
                    if ta == 0.0 && tb == 0.0 {
                        0.0
                    } else {
                        let (pa, pb) = self.cached_partials(s, v, part)?;
                        pa * ta + pb * tb
                    }
                }
            };
        }
        Ok(())
    }

    /// Jacobian-vector product `J(x) d` (`out.len() == ncon`).
    pub fn jvp(
        &self,
        x: &[f64],
        p: &[f64],
        d: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("direction", d.len(), self.nvar())?;
        self.check_len("JVP output", out.len(), self.ncon())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.tangent_sweep(ws.eval.values(), &ws.part, d, &mut ws.tan)?;
        for (o, &s) in out.iter_mut().zip(self.model.constraint_slots()) {
            *o = ws.tan[s as usize];
        }
        Ok(())
    }

    /// Vector-Jacobian product `J(x)ᵀ w` (`out.len() == nvar`).
    pub fn vjp(
        &self,
        x: &[f64],
        p: &[f64],
        w: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("weights", w.len(), self.ncon())?;
        self.check_len("VJP output", out.len(), self.nvar())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        let v = ws.eval.values();
        ws.adj.clear();
        ws.adj.resize(v.len(), 0.0);
        for (&s, &wi) in self.model.constraint_slots().iter().zip(w) {
            ws.adj[s as usize] += wi;
        }
        for s in (0..v.len()).rev() {
            let a = ws.adj[s];
            if a != 0.0 && self.dep[s] {
                self.reverse_step(s, a, v, &ws.part, &mut ws.adj)?;
            }
        }
        self.gather(&ws.adj, out);
        Ok(())
    }

    /// Hessian-vector product of the Lagrangian `L = σ f(x) + Σ λᵢ cᵢ(x)` with direction `d`
    /// (`out.len() == nvar`). `f` is the total objective (minimize terms minus maximize terms).
    #[allow(clippy::too_many_arguments)]
    pub fn hvp(
        &self,
        x: &[f64],
        p: &[f64],
        sigma: f64,
        lambda: &[f64],
        d: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("multipliers", lambda.len(), self.ncon())?;
        self.check_len("direction", d.len(), self.nvar())?;
        self.check_len("HVP output", out.len(), self.nvar())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.fill_second_order(ws);
        self.hvp_after_sweep(sigma, lambda, d, ws, out)
    }

    fn hvp_after_sweep(
        &self,
        sigma: f64,
        lambda: &[f64],
        d: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        let v = ws.eval.values();
        self.tangent_sweep(v, &ws.part, d, &mut ws.tan)?;
        let n = v.len();
        ws.adj.clear();
        ws.adj.resize(n, 0.0);
        ws.adj_t.clear();
        ws.adj_t.resize(n, 0.0);
        for &(s, sense) in self.model.objective_slots() {
            ws.adj[s as usize] += sigma * sign(sense);
        }
        for (&s, &l) in self.model.constraint_slots().iter().zip(lambda) {
            ws.adj[s as usize] += l;
        }
        let (tan, adj, adj_t) = (&ws.tan, &mut ws.adj, &mut ws.adj_t);
        let (part, part2) = (&ws.part, &ws.part2);
        for s in (0..n).rev() {
            let (w, wt) = (adj[s], adj_t[s]);
            if (w == 0.0 && wt == 0.0) || !self.dep[s] {
                continue;
            }
            self.second_order_step(s, w, wt, v, part, part2, tan, adj, adj_t)?;
        }
        self.gather(&ws.adj_t, out);
        Ok(())
    }

    /// Second-order adjoint step (Griewank & Walther, ch. 5): for each operand `u` with local
    /// partial `p` and its directional derivative `ṗ`,
    /// `ū += w p` and `ū̇ += ẇ p + w ṗ`.
    #[allow(clippy::too_many_arguments)]
    fn second_order_step(
        &self,
        s: usize,
        w: f64,
        wt: f64,
        v: &[f64],
        part: &[(f64, f64)],
        part2: &[[f64; 3]],
        tan: &[f64],
        adj: &mut [f64],
        adj_t: &mut [f64],
    ) -> Result<(), ModelError> {
        let op = self.model.tape()[s];
        let (a, b) = children(&op);
        if a.is_none() {
            return Ok(());
        }
        let (pa, pb) = self.cached_partials(s, v, part)?;
        let l2 = part2[s];
        // Directional derivatives of the partials.
        let (dpa, dpb) = match op {
            TapeOp::Neg(_) | TapeOp::Bin(BinaryOp::Add | BinaryOp::Sub, _, _) => (0.0, 0.0),
            TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                let ta = tan[a as usize];
                if ta == 0.0 || w == 0.0 {
                    (0.0, 0.0)
                } else {
                    (l2[0] * ta, 0.0)
                }
            }
            TapeOp::Table2(_, a, b) => {
                let (ta, tb) = (tan[a as usize], tan[b as usize]);
                if w == 0.0 || (ta == 0.0 && tb == 0.0) {
                    (0.0, 0.0)
                } else {
                    (l2[0] * ta + l2[1] * tb, l2[1] * ta + l2[2] * tb)
                }
            }
            TapeOp::Bin(op, a, b) => {
                let (x, y) = (v[a as usize], v[b as usize]);
                let (ta, tb) = (tan[a as usize], tan[b as usize]);
                match op {
                    BinaryOp::Mul => (tb, ta),
                    BinaryOp::Div => {
                        let dpa = -tb / (y * y);
                        let dpb = -ta / (y * y) + 2.0 * x * tb / (y * y * y);
                        (dpa, dpb)
                    }
                    BinaryOp::Pow => {
                        let mut dpa = 0.0;
                        if ta != 0.0 && w != 0.0 {
                            dpa += l2[0] * ta;
                        }
                        if tb != 0.0 && w != 0.0 {
                            // d/db [b a^(b-1)] = a^(b-1) (1 + b ln a); a > 0 here (checked in partials).
                            dpa += l2[1] * tb;
                        }
                        let dpb = if self.dep[b as usize] && w != 0.0 {
                            // d[v ln a] = ln a dv + (v/a) da
                            l2[2] * (pa * ta + pb * tb) + v[s] / x * ta
                        } else {
                            0.0
                        };
                        (dpa, dpb)
                    }
                    BinaryOp::Add | BinaryOp::Sub => unreachable!(),
                }
            }
            TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_) => unreachable!(),
        };
        if !dpa.is_finite() {
            return Err(self.bad(s, "first operand (second order)", dpa));
        }
        if !dpb.is_finite() {
            return Err(self.bad(s, "second operand (second order)", dpb));
        }
        if let Some(a) = a.filter(|&a| self.dep[a as usize]) {
            adj[a as usize] += w * pa;
            adj_t[a as usize] += wt * pa + w * dpa;
        }
        if let Some(b) = b.filter(|&b| self.dep[b as usize]) {
            adj[b as usize] += w * pb;
            adj_t[b as usize] += wt * pb + w * dpb;
        }
        Ok(())
    }

    /// Lower-triangle Lagrangian Hessian values in [`DiffModel::hessian_pattern`] order.
    pub fn hessian_values(
        &self,
        x: &[f64],
        p: &[f64],
        sigma: f64,
        lambda: &[f64],
        ws: &mut AdWorkspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("multipliers", lambda.len(), self.ncon())?;
        self.check_len("Hessian output", out.len(), self.hess.nnz())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.fill_second_order(ws);
        let nv = self.nvar();
        let mut dir = std::mem::take(&mut ws.dir);
        let mut hv = std::mem::take(&mut ws.hv);
        dir.clear();
        dir.resize(nv, 0.0);
        hv.resize(nv, 0.0);
        let mut res = Ok(());
        for (cols, nnz) in self.color_cols.iter().zip(&self.color_nnz) {
            for &j in cols {
                dir[j as usize] = 1.0;
            }
            res = self.hvp_after_sweep(sigma, lambda, &dir, ws, &mut hv);
            if res.is_err() {
                break;
            }
            for &(k, row) in nnz {
                out[k as usize] = hv[row as usize];
            }
            for &j in cols {
                dir[j as usize] = 0.0;
            }
        }
        ws.dir = dir;
        ws.hv = hv;
        res
    }

    /// Second-order forward Taylor sweep along `dir`: computes `(tan[s], tan2[s])` = `(v'(0), v''(0))`
    /// where `v_s(t) = v_s + tan[s] t + ½ tan2[s] t² + O(t³)` along `x(t) = x + t dir`.
    #[allow(clippy::too_many_arguments)]
    fn tangent2_sweep(
        &self,
        v: &[f64],
        part: &[(f64, f64)],
        part2: &[[f64; 3]],
        dir: &[f64],
        tan: &mut Vec<f64>,
        tan2: &mut Vec<f64>,
    ) -> Result<(), ModelError> {
        let n = v.len();
        tan.resize(n, 0.0);
        tan2.resize(n, 0.0);
        for (s, op) in self.model.tape().iter().enumerate() {
            let (t1, t2) = match *op {
                TapeOp::Const(_) | TapeOp::Param(_) => (0.0, 0.0),
                TapeOp::Var(k) => (dir[k as usize], 0.0),
                _ if !self.dep[s] => (0.0, 0.0),
                TapeOp::Neg(a) => (-tan[a as usize], -tan2[a as usize]),
                TapeOp::Call(_, a) | TapeOp::Table1(_, a) => {
                    let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                    if ta == 0.0 && ta2 == 0.0 {
                        (0.0, 0.0)
                    } else {
                        let pa = self.cached_partials(s, v, part)?.0;
                        let t1 = pa * ta;
                        let q = if ta == 0.0 {
                            0.0
                        } else {
                            part2[s][0] * ta * ta
                        };
                        let t2 = pa * ta2 + q;
                        (t1, t2)
                    }
                }
                TapeOp::Table2(_, a, b) => {
                    let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                    let (tb, tb2) = (tan[b as usize], tan2[b as usize]);
                    if ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0 {
                        (0.0, 0.0)
                    } else {
                        let (pa, pb) = self.cached_partials(s, v, part)?;
                        let l2 = part2[s];
                        let t1 = pa * ta + pb * tb;
                        let t2 = pa * ta2
                            + pb * tb2
                            + l2[0] * ta * ta
                            + 2.0 * l2[1] * ta * tb
                            + l2[2] * tb * tb;
                        (t1, t2)
                    }
                }
                TapeOp::Bin(op, a, b) => {
                    let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                    let (tb, tb2) = (tan[b as usize], tan2[b as usize]);
                    match op {
                        BinaryOp::Add => (ta + tb, ta2 + tb2),
                        BinaryOp::Sub => (ta - tb, ta2 - tb2),
                        BinaryOp::Mul => {
                            let (x, y) = (v[a as usize], v[b as usize]);
                            (y * ta + x * tb, y * ta2 + 2.0 * ta * tb + x * tb2)
                        }
                        BinaryOp::Div => {
                            if ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0 {
                                (0.0, 0.0)
                            } else {
                                let y = v[b as usize];
                                let t1 = (ta - v[s] * tb) / y;
                                let t2 = (ta2 - 2.0 * tb * t1 - v[s] * tb2) / y;
                                (t1, t2)
                            }
                        }
                        BinaryOp::Pow => {
                            if ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0 {
                                (0.0, 0.0)
                            } else {
                                let (pa, pb) = self.cached_partials(s, v, part)?;
                                let t1 = pa * ta + pb * tb;
                                let t2 = if !self.dep[b as usize] {
                                    let q = if ta == 0.0 {
                                        0.0
                                    } else {
                                        part2[s][0] * ta * ta
                                    };
                                    pa * ta2 + q
                                } else {
                                    // Variable exponent: `cached_partials` guaranteed x > 0.
                                    let (x, y) = (v[a as usize], v[b as usize]);
                                    let l = x.ln();
                                    let dl = ta / x;
                                    let ddl = (ta2 - ta * dl) / x;
                                    let u = tb * l + y * dl;
                                    let du = tb2 * l + 2.0 * tb * dl + y * ddl;
                                    t1 * u + v[s] * du
                                };
                                (t1, t2)
                            }
                        }
                    }
                }
            };
            if !t1.is_finite() {
                return Err(self.bad(s, "forward tangent", t1));
            }
            if !t2.is_finite() {
                return Err(self.bad(s, "second-order forward tangent", t2));
            }
            tan[s] = t1;
            tan2[s] = t2;
        }
        Ok(())
    }

    /// Constraint curvature vector `c_dd[r] = dᵀ ∇²cᵣ(x) d` (`c_dd.len() == ncon`) in a single
    /// second-order forward sweep (`O(tape)`).
    pub fn constraint_curvature(
        &self,
        x: &[f64],
        p: &[f64],
        d: &[f64],
        ws: &mut AdWorkspace,
        c_dd: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("direction", d.len(), self.nvar())?;
        self.check_len("constraint curvature output", c_dd.len(), self.ncon())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.fill_second_order(ws);
        self.tangent2_sweep(
            ws.eval.values(),
            &ws.part,
            &ws.part2,
            d,
            &mut ws.tan,
            &mut ws.tan2,
        )?;
        for (o, &s) in c_dd.iter_mut().zip(self.model.constraint_slots()) {
            *o = ws.tan2[s as usize];
        }
        Ok(())
    }

    /// Exact third-order directional derivative of the Lagrangian and second-order directional
    /// curvature of the constraints along `(d, d_lambda)` in one forward + one reverse sweep
    /// (`O(tape)`, Griewank & Walther ch. 13):
    ///
    /// - `c_dd[r] = dᵀ ∇²cᵣ(x) d` (`c_dd.len() == ncon`);
    /// - `tvvp[i] = (∇³L(x, λ)[d, d] + 2 Σᵣ d_lambdaᵣ ∇²cᵣ(x) d)ᵢ` (`tvvp.len() == nvar`),
    ///   where `L(x, λ) = σ f(x) + Σᵣ λᵣ cᵣ(x)`.
    ///
    /// Pass `d_lambda = &[0.0; ncon]` for pure `∇³L(x, λ)[d, d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn third_order_directional(
        &self,
        x: &[f64],
        p: &[f64],
        sigma: f64,
        lambda: &[f64],
        d: &[f64],
        d_lambda: &[f64],
        ws: &mut AdWorkspace,
        c_dd: &mut [f64],
        tvvp: &mut [f64],
    ) -> Result<(), ModelError> {
        self.check_len("multipliers", lambda.len(), self.ncon())?;
        self.check_len("multiplier direction", d_lambda.len(), self.ncon())?;
        self.check_len("direction", d.len(), self.nvar())?;
        self.check_len("constraint curvature output", c_dd.len(), self.ncon())?;
        self.check_len("third-order output", tvvp.len(), self.nvar())?;
        self.ensure_swept(x, p, ws)?;
        self.fill_partials(ws);
        self.fill_second_order(ws);
        let v = ws.eval.values();
        self.tangent2_sweep(v, &ws.part, &ws.part2, d, &mut ws.tan, &mut ws.tan2)?;
        for (o, &s) in c_dd.iter_mut().zip(self.model.constraint_slots()) {
            *o = ws.tan2[s as usize];
        }
        let n = v.len();
        ws.adj.clear();
        ws.adj.resize(n, 0.0);
        ws.adj_t.clear();
        ws.adj_t.resize(n, 0.0);
        ws.adj_t2.clear();
        ws.adj_t2.resize(n, 0.0);
        for &(s, sense) in self.model.objective_slots() {
            ws.adj[s as usize] += sigma * sign(sense);
        }
        for ((&s, &l), &dl) in self
            .model
            .constraint_slots()
            .iter()
            .zip(lambda)
            .zip(d_lambda)
        {
            ws.adj[s as usize] += l;
            ws.adj_t[s as usize] += dl;
        }
        let (tan, tan2) = (&ws.tan, &ws.tan2);
        let (adj, adj_t, adj_t2) = (&mut ws.adj, &mut ws.adj_t, &mut ws.adj_t2);
        let (part, part2) = (&ws.part, &ws.part2);
        for s in (0..n).rev() {
            let (w, wt, wt2) = (adj[s], adj_t[s], adj_t2[s]);
            if (w == 0.0 && wt == 0.0 && wt2 == 0.0) || !self.dep[s] {
                continue;
            }
            self.third_order_step(s, w, wt, wt2, v, part, part2, tan, tan2, adj, adj_t, adj_t2)?;
        }
        self.gather(&ws.adj_t2, tvvp);
        Ok(())
    }

    /// Third-order adjoint step (Leibniz rule over 2nd-order univariate Taylor series):
    /// `ū += w p`, `ū̇ += ẇ p + w ṗ`, `ṻ += ẅ p + 2 ẇ ṗ + w p̈`.
    #[allow(clippy::too_many_arguments)]
    fn third_order_step(
        &self,
        s: usize,
        w: f64,
        wt: f64,
        wt2: f64,
        v: &[f64],
        part: &[(f64, f64)],
        part2: &[[f64; 3]],
        tan: &[f64],
        tan2: &[f64],
        adj: &mut [f64],
        adj_t: &mut [f64],
        adj_t2: &mut [f64],
    ) -> Result<(), ModelError> {
        let op = self.model.tape()[s];
        let (a, b) = children(&op);
        if a.is_none() {
            return Ok(());
        }
        let (pa, pb) = self.cached_partials(s, v, part)?;
        let need_p1 = w != 0.0 || wt != 0.0;
        let need_p2 = w != 0.0;
        let (dpa, ddpa, dpb, ddpb) = match op {
            TapeOp::Neg(_) | TapeOp::Bin(BinaryOp::Add | BinaryOp::Sub, _, _) => {
                (0.0, 0.0, 0.0, 0.0)
            }
            TapeOp::Call(f, a) => {
                let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                let f2 = part2[s][0];
                let dpa = if need_p1 && ta != 0.0 { f2 * ta } else { 0.0 };
                let ddpa = if need_p2 && (ta != 0.0 || ta2 != 0.0) {
                    let t_lin = if ta2 != 0.0 { f2 * ta2 } else { 0.0 };
                    let t_quad = if ta != 0.0 {
                        local::d3(f, v[a as usize], v[s]) * ta * ta
                    } else {
                        0.0
                    };
                    t_lin + t_quad
                } else {
                    0.0
                };
                (dpa, ddpa, 0.0, 0.0)
            }
            TapeOp::Table1(t, a) => {
                let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                if !need_p1 || (ta == 0.0 && ta2 == 0.0) {
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    let (_, _, f2, f3) = self.table(t).eval1_d3(v[a as usize]);
                    (f2 * ta, f2 * ta2 + f3 * ta * ta, 0.0, 0.0)
                }
            }
            TapeOp::Table2(t, a, b) => {
                let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                let (tb, tb2) = (tan[b as usize], tan2[b as usize]);
                if !need_p1 || (ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0) {
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    let p3 = self.table(t).eval2_d3(v[a as usize], v[b as usize]);
                    let dpa = p3.dxx * ta + p3.dxy * tb;
                    let dpb = p3.dxy * ta + p3.dyy * tb;
                    let ddpa = p3.dxx * ta2
                        + p3.dxy * tb2
                        + p3.dxxx * ta * ta
                        + 2.0 * p3.dxxy * ta * tb
                        + p3.dxyy * tb * tb;
                    let ddpb = p3.dxy * ta2
                        + p3.dyy * tb2
                        + p3.dxxy * ta * ta
                        + 2.0 * p3.dxyy * ta * tb
                        + p3.dyyy * tb * tb;
                    (dpa, ddpa, dpb, ddpb)
                }
            }
            TapeOp::Bin(op, a, b) => {
                let (ta, ta2) = (tan[a as usize], tan2[a as usize]);
                let (tb, tb2) = (tan[b as usize], tan2[b as usize]);
                match op {
                    BinaryOp::Mul => (tb, tb2, ta, ta2),
                    BinaryOp::Div => {
                        if !need_p1 || (ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0) {
                            (0.0, 0.0, 0.0, 0.0)
                        } else {
                            let y = v[b as usize];
                            let dpa = -tb * pa / y;
                            let ddpa = -(tb2 * pa + 2.0 * tb * dpa) / y;
                            let dpb = -(tan[s] + tb * pb) / y;
                            let ddpb = -(tan2[s] + 2.0 * tb * dpb + tb2 * pb) / y;
                            (dpa, ddpa, dpb, ddpb)
                        }
                    }
                    BinaryOp::Pow => {
                        if !need_p1 || (ta == 0.0 && ta2 == 0.0 && tb == 0.0 && tb2 == 0.0) {
                            (0.0, 0.0, 0.0, 0.0)
                        } else if !self.dep[b as usize] {
                            let f2 = part2[s][0];
                            let dpa = if ta != 0.0 { f2 * ta } else { 0.0 };
                            let ddpa = if need_p2 {
                                let t_lin = if ta2 != 0.0 { f2 * ta2 } else { 0.0 };
                                let t_quad = if ta != 0.0 {
                                    pow_daaa(v[a as usize], v[b as usize]) * ta * ta
                                } else {
                                    0.0
                                };
                                t_lin + t_quad
                            } else {
                                0.0
                            };
                            (dpa, ddpa, 0.0, 0.0)
                        } else {
                            let (x, y, vs, tv, tv2) =
                                (v[a as usize], v[b as usize], v[s], tan[s], tan2[s]);
                            let l = x.ln();
                            let dl = ta / x;
                            let ddl = (ta2 - ta * dl) / x;
                            let dpb = tv * l + vs * dl;
                            let ddpb = tv2 * l + 2.0 * tv * dl + vs * ddl;
                            let (dpa, ddpa) = if self.dep[a as usize] {
                                let dq = tb * vs + y * tv;
                                let ddq = tb2 * vs + 2.0 * tb * tv + y * tv2;
                                let dpa = (dq - pa * ta) / x;
                                let ddpa = (ddq - 2.0 * dpa * ta - pa * ta2) / x;
                                (dpa, ddpa)
                            } else {
                                (0.0, 0.0)
                            };
                            (dpa, ddpa, dpb, ddpb)
                        }
                    }
                    BinaryOp::Add | BinaryOp::Sub => unreachable!(),
                }
            }
            TapeOp::Const(_) | TapeOp::Var(_) | TapeOp::Param(_) => unreachable!(),
        };
        if !dpa.is_finite() {
            return Err(self.bad(s, "first operand (second order)", dpa));
        }
        if need_p2 && !ddpa.is_finite() {
            return Err(self.bad(s, "first operand (third order)", ddpa));
        }
        if !dpb.is_finite() {
            return Err(self.bad(s, "second operand (second order)", dpb));
        }
        if need_p2 && !ddpb.is_finite() {
            return Err(self.bad(s, "second operand (third order)", ddpb));
        }
        if let Some(a) = a.filter(|&a| self.dep[a as usize]) {
            let i = a as usize;
            adj[i] += w * pa;
            adj_t[i] += wt * pa + w * dpa;
            adj_t2[i] += wt2 * pa + 2.0 * wt * dpa + if w != 0.0 { w * ddpa } else { 0.0 };
        }
        if let Some(b) = b.filter(|&b| self.dep[b as usize]) {
            let i = b as usize;
            adj[i] += w * pb;
            adj_t[i] += wt * pb + w * dpb;
            adj_t2[i] += wt2 * pb + 2.0 * wt * dpb + if w != 0.0 { w * ddpb } else { 0.0 };
        }
        Ok(())
    }
}

fn sign(sense: Sense) -> f64 {
    match sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    }
}

/// `∂(a^b)/∂a = b a^(b-1)`, exact for the common integer exponents.
fn pow_da(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        0.0
    } else if b == 1.0 {
        1.0
    } else if b == 2.0 {
        2.0 * a
    } else {
        b * a.powf(b - 1.0)
    }
}

/// `∂²(a^b)/∂a² = b (b-1) a^(b-2)`.
fn pow_daa(a: f64, b: f64) -> f64 {
    if b == 0.0 || b == 1.0 {
        0.0
    } else if b == 2.0 {
        2.0
    } else {
        b * (b - 1.0) * a.powf(b - 2.0)
    }
}

/// `∂³(a^b)/∂a³ = b (b-1) (b-2) a^(b-3)`.
fn pow_daaa(a: f64, b: f64) -> f64 {
    if b == 0.0 || b == 1.0 || b == 2.0 {
        0.0
    } else if b == 3.0 {
        6.0
    } else {
        b * (b - 1.0) * (b - 2.0) * a.powf(b - 3.0)
    }
}
