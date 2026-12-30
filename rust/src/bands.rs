//! Products with the sparse matrices of powder patterns: a short run of points for each peak.

use crate::profile::Out;
use rayon::prelude::*;

const ROWS: usize = 256;

#[inline(always)]
fn part<const F: bool>(
    values: &[f64], rows: &[i32], start: &[i32], v: &[f64], k: usize, from: usize, out: &mut [f64],
) {
    out.fill(0.0);
    let to = from + out.len() / k;
    for (j, by) in v.chunks_exact(k).enumerate() {
        let (a, b) = (start[j] as usize, start[j + 1] as usize);
        if a == b || (rows[b - 1] as usize) < from || rows[a] as usize >= to {
            continue;
        }
        let mine = &rows[a..b];
        let first = a + mine.partition_point(|&r| (r as usize) < from);
        let last = a + mine.partition_point(|&r| (r as usize) < to);
        if k == 1 {
            let by = by[0];
            for (&r, &value) in rows[first..last].iter().zip(&values[first..last]) {
                out[r as usize - from] += value * by;
            }
            continue;
        }
        for (&r, &value) in rows[first..last].iter().zip(&values[first..last]) {
            let at = (r as usize - from) * k;
            for (o, &b) in out[at..at + k].iter_mut().zip(by) {
                *o = if F { b.mul_add(value, *o) } else { *o + b * value };
            }
        }
    }
}

fn dispatched(
    values: &[f64], rows: &[i32], start: &[i32], v: &[f64], k: usize, from: usize, out: &mut [f64],
) {
    crate::dispatch!(part(values: &[f64], rows: &[i32], start: &[i32], v: &[f64], k: usize,
                          from: usize, out: &mut [f64]))
}

/// The columns of the result, of `n` rows each, one after the other in `out`.
pub fn times(values: &[f64], rows: &[i32], start: &[i32], v: &[f64], n: usize, out: &mut [f64]) {
    let k = out.len() / n;
    let to = Out(out.as_mut_ptr(), n);
    // each part of the points by itself, so that the sums do not depend on the threads
    (0..n.div_ceil(ROWS)).into_par_iter().for_each_init(
        || vec![0.0; ROWS * k],
        |own, part| {
            let from = part * ROWS;
            let count = ROWS.min(n - from);
            let own = &mut own[..count * k];
            dispatched(values, rows, start, v, k, from, own);
            let to = to;
            for column in 0..k {
                for i in 0..count {
                    // SAFETY: the rows of a part are its own
                    unsafe { *to.0.add(column * to.1 + from + i) = own[i * k + column] };
                }
            }
        },
    );
}
