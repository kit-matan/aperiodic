//! Gauss quadrature for distributions given as points with weights: Lanczos' recursion with full
//! reorthogonalisation, which gives the tridiagonal matrix of the rule.

use crate::dispatch;
use crate::lanes::{V, ZERO};
use rayon::prelude::*;

/// For each distribution, a row of `x` and of `q`, the roots of its weights with a sum of squares
/// of one: the diagonal (n numbers for each) and what is beside it (n as well, the last one 0).
pub fn tridiagonal(x: &[f64], q: &[f64], n: usize, diagonal: &mut [f64], beside: &mut [f64]) {
    let points = x.len() / (diagonal.len() / n).max(1);
    diagonal
        .par_chunks_mut(n)
        .zip(beside.par_chunks_mut(n))
        .zip(x.par_chunks(points.max(1)).zip(q.par_chunks(points.max(1))))
        .for_each(|((diagonal, beside), (x, q))| {
            dispatch!(one(x: &[f64], q: &[f64], diagonal: &mut [f64], beside: &mut [f64]))
        });
}

fn lanes(x: &[f64]) -> Vec<V> {
    x.chunks(8)
        .map(|c| V(std::array::from_fn(|k| c.get(k).copied().unwrap_or(0.0))))
        .collect()
}

#[inline(always)]
fn dot<const F: bool>(a: &[V], b: &[V]) -> f64 {
    let sum = a.iter().zip(b).fold(ZERO, |sum, (&a, &b)| a.mul_add::<F>(b, sum));
    sum.0.iter().sum()
}

#[inline(always)]
fn one<const F: bool>(x: &[f64], q: &[f64], diagonal: &mut [f64], beside: &mut [f64]) {
    let (x, n) = (lanes(x), diagonal.len());
    let mut basis = lanes(q);
    let size = basis.len();
    for k in 0..n {
        let mut r: Vec<V> = x.iter().zip(&basis[k * size..]).map(|(&x, &q)| x * q).collect();
        diagonal[k] = dot::<F>(&r, &basis[k * size..]);
        for _ in 0..2 {
            for done in basis.chunks_exact(size) {
                let along = V::all(-dot::<F>(done, &r));
                r.iter_mut().zip(done).for_each(|(r, &d)| *r = d.mul_add::<F>(along, *r));
            }
        }
        let length = dot::<F>(&r, &r).sqrt();
        // less is the rounding of a distribution that has no more points
        let (length, scale) = if length > 1e-13 { (length, 1.0 / length) } else { (0.0, 0.0) };
        beside[k] = if k + 1 < n { length } else { 0.0 };
        basis.extend(r.iter().map(|&r| r * scale));
    }
}
