//! The normal equations of a least-squares problem.

use matrixmultiply::dgemm;
use rayon::prelude::*;

const ROWS: usize = 256;
const COLUMNS: usize = 48;
const PARTS: usize = 16;                     // always the same, and so is the rounding

/// matrix = d^T diag(w) d and vector = d^T (w r); d has a row for each of the w.
pub fn equations(d: &[f64], w: &[f64], r: &[f64], matrix: &mut [f64], vector: &mut [f64]) {
    let k = vector.len();
    if k == 0 {
        return;
    }
    let size = w.len().div_ceil(PARTS).next_multiple_of(ROWS);
    let parts: Vec<_> = (0..w.len().div_ceil(size.max(1)))
        .into_par_iter()
        .map(|p| part(d, w, r, k, p * size..w.len().min((p + 1) * size)))
        .collect();
    matrix.fill(0.0);
    vector.fill(0.0);
    for (a, b) in &parts {
        matrix.iter_mut().zip(a).for_each(|(x, y)| *x += y);
        vector.iter_mut().zip(b).for_each(|(x, y)| *x += y);
    }
    for i in 0..k {
        for j in 0..i {
            matrix[i * k + j] = matrix[j * k + i];
        }
    }
}

/// What some of the rows add; only the upper half of the matrix is right.
fn part(d: &[f64], w: &[f64], r: &[f64], k: usize, all: std::ops::Range<usize>)
        -> (Vec<f64>, Vec<f64>) {
    let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
    let mut weighted = Vec::with_capacity(ROWS * k);
    for start in all.clone().step_by(ROWS) {
        let rows = start..all.end.min(start + ROWS);
        let n = rows.len();
        let here = &d[rows.start * k..rows.end * k];
        weighted.clear();
        for (line, i) in here.chunks_exact(k).zip(rows) {
            weighted.extend(line.iter().map(|v| v * w[i]));
            let e = w[i] * r[i];
            b.iter_mut().zip(line).for_each(|(b, v)| *b += e * v);
        }
        for j in (0..k).step_by(COLUMNS) {
            // SAFETY: rows j .. j + wide and columns j .. k of a, all inside the arrays
            unsafe {
                dgemm(COLUMNS.min(k - j), n, k - j, 1.0, weighted.as_ptr().add(j), 1, k as isize,
                      here.as_ptr().add(j), k as isize, 1, 1.0,
                      a.as_mut_ptr().add(j * k + j), k as isize, 1);
            }
        }
    }
    (a, b)
}
