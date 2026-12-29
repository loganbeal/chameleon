//! Column colorings of the symmetric Lagrangian Hessian for compressed evaluation.
//!
//! The Hessian is evaluated as one Hessian-vector product (HVP) per color, with the seed vector
//! equal to 1 on that color's columns. Every structurally nonzero lower-triangle entry
//! `H[i][j]` must then be readable from one HVP: row `r` of the HVP for color `c` holds
//! `Σ_{t: color(t) = c} H[r][t]`, which equals the wanted entry when exactly one column of
//! color `c` is structurally nonzero in row `r` ("direct recovery"). Two colorings are computed
//! and the one with fewer colors is used:
//!
//! * **Distance-2**: two columns that share a row get different colors, so every entry is read
//!   from its own column's HVP. Simple, but one variable coupled with all others (a free final
//!   time multiplying every collocation equation gives an arrowhead Hessian) forces every column
//!   into its own color: about `n` HVPs per Hessian.
//! * **Star coloring** (distance-1 coloring in which every path on four vertices uses at least
//!   three colors) of the off-diagonal adjacency graph, greedy in largest-degree-first order,
//!   after A. H. Gebremedhin, F. Manne, A. Pothen, "What color is your Jacobian? Graph coloring
//!   for computing derivatives", SIAM Review 47(4), 2005, §4.2 and Algorithm 4.1. In a star
//!   coloring each two-colored subgraph is a collection of stars, so for every edge one end
//!   is a leaf of its star and reads the entry directly. An arrowhead needs two colors.
//!
//! No code was copied. Whichever coloring is chosen, every entry's recovery is checked
//! structurally here (exactly one column of the read color in the read row); a coloring that
//! fails the check is never used, so correctness does not rest on the greedy algorithm.

/// Upper bound on the star coloring's inner-loop work; above it the distance-2 coloring is
/// used (dense Hessians, where star coloring cannot beat `n` colors anyway).
const STAR_WORK_LIMIT: u64 = 50_000_000;

/// Seeds and recovery map: `(columns per color, per color (nnz index, row to read))`.
pub(crate) type Seeds = (Vec<Vec<u32>>, Vec<Vec<(u32, u32)>>);

/// Colorings of the Hessian with lower-triangle pattern `hess` and full symmetric adjacency
/// `sym` (`sym[i]` lists every `j` with `H[i][j]` structurally nonzero, diagonal included once).
pub(crate) fn hessian_seeds(hess: &crate::pattern::CsrPattern, sym: &[Vec<u32>]) -> Seeds {
    let d2 = distance2(sym);
    let best = match star(sym) {
        Some(st) if colors(&st) < colors(&d2) => {
            recovery(hess, sym, &st).or_else(|| recovery(hess, sym, &d2))
        }
        _ => recovery(hess, sym, &d2),
    };
    best.expect("distance-2 coloring always admits direct recovery")
}

fn colors(color: &[u32]) -> u32 {
    color
        .iter()
        .filter(|&&c| c != u32::MAX)
        .map(|&c| c + 1)
        .max()
        .unwrap_or(0)
}

fn smallest_allowed(forbidden: &[usize], stamp: usize) -> u32 {
    let c = (0..)
        .find(|&c| forbidden.get(c).copied() != Some(stamp))
        .unwrap();
    c as u32
}

fn forbid(forbidden: &mut Vec<usize>, c: u32, stamp: usize) {
    let c = c as usize;
    if forbidden.len() <= c {
        forbidden.resize(c + 1, usize::MAX);
    }
    forbidden[c] = stamp;
}

/// Greedy distance-2 coloring in index order (columns with no Hessian entry stay uncolored).
fn distance2(sym: &[Vec<u32>]) -> Vec<u32> {
    let mut color = vec![u32::MAX; sym.len()];
    let mut forbidden = Vec::new();
    for j in 0..sym.len() {
        if sym[j].is_empty() {
            continue;
        }
        for &row in &sym[j] {
            for &k in &sym[row as usize] {
                let c = color[k as usize];
                if c != u32::MAX {
                    forbid(&mut forbidden, c, j);
                }
            }
        }
        color[j] = smallest_allowed(&forbidden, j);
    }
    color
}

/// Greedy star coloring (Gebremedhin, Manne, Pothen 2005, Algorithm 4.1) of the off-diagonal
/// graph, largest degree first. `None` when the work limit is exceeded.
fn star(sym: &[Vec<u32>]) -> Option<Vec<u32>> {
    let n = sym.len();
    let adj: Vec<Vec<u32>> = (0..n)
        .map(|v| {
            sym[v]
                .iter()
                .copied()
                .filter(|&w| w as usize != v)
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).filter(|&v| !sym[v].is_empty()).collect();
    order.sort_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then(a.cmp(&b)));
    let mut color = vec![u32::MAX; n];
    let mut forbidden = Vec::new();
    let mut work: u64 = 0;
    for &v in &order {
        for &w in &adj[v] {
            let cw = color[w as usize];
            if cw != u32::MAX {
                forbid(&mut forbidden, cw, v);
            }
        }
        for &w in &adj[v] {
            let cw = color[w as usize];
            if cw == u32::MAX {
                // v and a colored neighbor x of the uncolored w must differ (v-w-x).
                for &x in &adj[w as usize] {
                    let cx = color[x as usize];
                    if cx != u32::MAX {
                        forbid(&mut forbidden, cx, v);
                    }
                }
                work += adj[w as usize].len() as u64;
            } else {
                // Path v-w-x-y with color(y) = color(w): giving v color(x) would make it a
                // two-colored path on four vertices.
                for &x in &adj[w as usize] {
                    let cx = color[x as usize];
                    if x as usize == v || cx == u32::MAX {
                        continue;
                    }
                    work += adj[x as usize].len() as u64;
                    if adj[x as usize]
                        .iter()
                        .any(|&y| y != w && color[y as usize] == cw)
                    {
                        forbid(&mut forbidden, cx, v);
                    }
                }
            }
            if work > STAR_WORK_LIMIT {
                return None;
            }
        }
        color[v] = smallest_allowed(&forbidden, v);
    }
    Some(color)
}

/// Direct-recovery map for `color`, or `None` if some entry cannot be read from one HVP.
fn recovery(hess: &crate::pattern::CsrPattern, sym: &[Vec<u32>], color: &[u32]) -> Option<Seeds> {
    let ncolors = colors(color) as usize;
    let mut cols: Vec<Vec<u32>> = vec![Vec::new(); ncolors];
    for (j, &c) in color.iter().enumerate() {
        if c != u32::MAX {
            cols[c as usize].push(j as u32);
        }
    }
    // Row r of color c's HVP is exactly H[r][s] iff s is the only column of color c in row r.
    let unique = |r: usize, s: u32, c: u32| {
        sym[r].iter().filter(|&&t| color[t as usize] == c).count() == 1 && color[s as usize] == c
    };
    let mut nnz: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ncolors];
    for i in 0..hess.nrows {
        for k in hess.row_ptr[i]..hess.row_ptr[i + 1] {
            let j = hess.col_idx[k];
            let (ci, cj) = (color[i], color[j as usize]);
            if unique(i, j, cj) {
                nnz[cj as usize].push((k as u32, i as u32));
            } else if unique(j as usize, i as u32, ci) {
                nnz[ci as usize].push((k as u32, j));
            } else {
                return None;
            }
        }
    }
    Some((cols, nnz))
}

/// Greedy CPR column coloring (Curtis, Powell & Reid 1974; Gebremedhin, Manne & Pothen 2005, §3.1)
/// of a general rectangular Jacobian sparsity pattern `jac`.
///
/// Two columns conflict iff they both appear in at least one row of `jac`. Columns are colored in
/// largest-row-degree-first order; every structurally nonzero entry `J[r][j]` is then read directly
/// from row `r` of the forward tangent sweep seeded on `color(j)`.
pub(crate) fn jacobian_column_seeds(jac: &crate::pattern::CsrPattern) -> Seeds {
    let ncols = jac.ncols;
    let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); ncols];
    for r in 0..jac.nrows {
        for &j in jac.row(r) {
            col_rows[j as usize].push(r as u32);
        }
    }
    let mut order: Vec<usize> = (0..ncols).filter(|&j| !col_rows[j].is_empty()).collect();
    if order.is_empty() {
        return (Vec::new(), Vec::new());
    }
    order.sort_by(|&a, &b| col_rows[b].len().cmp(&col_rows[a].len()).then(a.cmp(&b)));

    let mut color = vec![u32::MAX; ncols];
    let mut forbidden = Vec::new();
    for (step, &j) in order.iter().enumerate() {
        for &r in &col_rows[j] {
            for &k in jac.row(r as usize) {
                let c = color[k as usize];
                if c != u32::MAX {
                    forbid(&mut forbidden, c, step);
                }
            }
        }
        color[j] = smallest_allowed(&forbidden, step);
    }

    let ncolors = colors(&color) as usize;
    let mut cols: Vec<Vec<u32>> = vec![Vec::new(); ncolors];
    for (j, &c) in color.iter().enumerate() {
        if c != u32::MAX {
            cols[c as usize].push(j as u32);
        }
    }
    let mut nnz: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ncolors];
    for r in 0..jac.nrows {
        for k in jac.row_ptr[r]..jac.row_ptr[r + 1] {
            let j = jac.col_idx[k];
            let c = color[j as usize];
            debug_assert!(c != u32::MAX, "nonzero Jacobian column must be colored");
            nnz[c as usize].push((k as u32, r as u32));
        }
    }
    (cols, nnz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::CsrPattern;

    fn build(n: usize, lower: &[(u32, u32)]) -> (CsrPattern, Vec<Vec<u32>>) {
        let mut rows = vec![Vec::new(); n];
        let mut sym = vec![Vec::new(); n];
        for &(i, j) in lower {
            rows[i as usize].push(j);
            sym[i as usize].push(j);
            if i != j {
                sym[j as usize].push(i);
            }
        }
        for r in rows.iter_mut().chain(sym.iter_mut()) {
            r.sort_unstable();
        }
        (CsrPattern::from_rows(n, &rows), sym)
    }

    #[test]
    fn arrowhead_needs_two_colors_not_n() {
        // Hub variable 0 coupled with every other variable, plus a full diagonal.
        let n = 200u32;
        let mut lower: Vec<(u32, u32)> = (0..n).map(|i| (i, i)).collect();
        lower.extend((1..n).map(|i| (i, 0)));
        let (h, sym) = build(n as usize, &lower);
        assert_eq!(colors(&distance2(&sym)), n);
        let (cols, nnz) = hessian_seeds(&h, &sym);
        assert_eq!(cols.len(), 2);
        assert_eq!(nnz.iter().map(Vec::len).sum::<usize>(), h.nnz());
    }

    #[test]
    fn banded_plus_arrow_stays_small() {
        // Tridiagonal (collocation-like chain) plus a hub coupled with everything.
        let n = 500u32;
        let mut lower: Vec<(u32, u32)> = (0..n).map(|i| (i, i)).collect();
        lower.extend((2..n).map(|i| (i, i - 1)));
        lower.extend((1..n).map(|i| (i, 0)));
        let (h, sym) = build(n as usize, &lower);
        let (cols, _) = hessian_seeds(&h, &sym);
        assert!(cols.len() <= 6, "{} colors", cols.len());
    }

    /// Recover a random symmetric matrix from its compressed products `H·seed_c` and compare
    /// entry by entry. Exercises both colorings and the forced choice of each.
    #[test]
    fn recovery_is_exact_on_random_patterns() {
        let mut state = 0x2545_f491_4f6c_dd1du64; // deterministic LCG
        let mut rnd = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for trial in 0..200 {
            let n = 2 + (rnd() % 40) as usize;
            let mut lower = std::collections::BTreeSet::new();
            for i in 0..n as u32 {
                if rnd() % 3 != 0 {
                    lower.insert((i, i));
                }
                for j in 0..i {
                    if rnd() % 8 == 0 {
                        lower.insert((i, j));
                    }
                }
            }
            if trial % 4 == 0 {
                let hub = rnd() % n as u32; // arrowhead-like hub
                for v in 0..n as u32 {
                    lower.insert((hub.max(v), hub.min(v)));
                }
            }
            let lower: Vec<(u32, u32)> = lower.into_iter().collect();
            let (h, sym) = build(n, &lower);
            let mut dense = vec![vec![0.0f64; n]; n];
            for &(i, j) in &lower {
                let v = 1.0 + f64::from(rnd() % 1000);
                dense[i as usize][j as usize] = v;
                dense[j as usize][i as usize] = v;
            }
            let mut candidates = vec![hessian_seeds(&h, &sym)];
            if let Some(st) = star(&sym) {
                candidates.push(recovery(&h, &sym, &st).expect("star coloring recovers"));
            }
            candidates.push(recovery(&h, &sym, &distance2(&sym)).unwrap());
            for (cols, nnz) in candidates {
                let mut got = vec![f64::NAN; h.nnz()];
                for (cset, entries) in cols.iter().zip(&nnz) {
                    let hv: Vec<f64> = (0..n)
                        .map(|r| cset.iter().map(|&t| dense[r][t as usize]).sum())
                        .collect();
                    for &(k, row) in entries {
                        got[k as usize] = hv[row as usize];
                    }
                }
                let (rows, cs) = h.coordinates();
                for k in 0..h.nnz() {
                    assert_eq!(
                        got[k], dense[rows[k] as usize][cs[k] as usize],
                        "trial {trial}"
                    );
                }
            }
        }
    }

    /// A dense lower triangle of 150 columns exceeds the star-coloring work budget, so `star`
    /// gives up and the distance-2 coloring is used: every column needs its own color because any
    /// two columns share every row.
    #[test]
    fn star_gives_up_on_a_dense_pattern_and_distance2_is_used() {
        let n = 150u32;
        let lower: Vec<(u32, u32)> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        let (h, sym) = build(n as usize, &lower);
        assert!(star(&sym).is_none());
        let (cols, nnz) = hessian_seeds(&h, &sym);
        assert_eq!(cols.len(), n as usize);
        assert_eq!(nnz.iter().map(Vec::len).sum::<usize>(), h.nnz());
    }

    /// Path 0-1-2 with all columns the same color cannot recover entry (1, 0) uniquely; the
    /// distance-2 coloring can.
    #[test]
    fn recovery_fails_for_a_coloring_that_merges_adjacent_columns() {
        let (h, sym) = build(3, &[(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]);
        assert!(recovery(&h, &sym, &[0, 0, 0]).is_none());
        assert!(recovery(&h, &sym, &distance2(&sym)).is_some());
    }
}
