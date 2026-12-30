//! The sums over a column of layers that follow each other at random: `_sum` of
//! aperiodic/stacking.py.

use crate::Complex;
use rayon::prelude::*;

const ZERO: Complex = Complex::new(0.0, 0.0);
/// Points that one thread takes at a time.
const PORTION: usize = 512;

/// out += T v, for `n` layers.
fn apply(t: &[Complex], v: &[Complex], out: &mut [Complex]) {
    for (row, o) in t.chunks_exact(v.len()).zip(out) {
        for (a, b) in row.iter().zip(v) {
            *o += a * b;
        }
    }
}

/// For each point sum_{n=0}^{N-1} (1 - n/N) T^n f of two vectors f, by doubling: `w` is the sum of
/// the powers up to n - 1 and `v` that of n T^n, both applied to f, and `done` and `left` are the
/// same for the lowest bits of N.
pub fn columns(t: &[Complex], f: &[Complex], layers: usize, count: usize, out: &mut [Complex]) {
    let (square, pair) = (layers * layers, 2 * layers);
    out.par_chunks_mut(pair * PORTION).enumerate().for_each(|(portion, out)| {
        let mut step = vec![ZERO; square];
        let mut next = vec![ZERO; square];
        let mut sums = vec![ZERO; 6 * layers];
        for (k, out) in out.chunks_exact_mut(pair).enumerate() {
            let at = portion * PORTION + k;
            step.copy_from_slice(&t[at * square..][..square]);
            sums[..4 * layers].fill(ZERO);
            let (states, extra) = sums.split_at_mut(4 * layers);
            let mut halves = states.chunks_exact_mut(pair);
            let mut state = [halves.next().unwrap(), halves.next().unwrap()];
            for (s, f) in state.iter_mut().zip(f[at * pair..][..pair].chunks_exact(layers)) {
                s[..layers].copy_from_slice(f);
            }
            out.fill(ZERO);
            let mut left = [ZERO; 2 * WIDEST];
            let (mut n, mut bits) = (1.0, count);
            loop {
                let more = bits > 1;
                for (side, s) in state.iter_mut().enumerate() {
                    let (w, v) = s.split_at_mut(layers);
                    if bits & 1 == 1 {
                        let done = &mut out[side * layers..][..layers];
                        let left = &mut left[side * WIDEST..][..layers];
                        join(&step, n, w, v, done, left, extra);
                    }
                    if more {
                        let (a, b) = extra.split_at_mut(layers);
                        a.copy_from_slice(w);
                        b.copy_from_slice(v);
                        join(&step, n, a, b, w, v, &mut [ZERO; 2 * WIDEST]);
                    }
                }
                bits >>= 1;
                if bits == 0 {
                    break;
                }
                next.fill(ZERO);
                for (row, new) in step.chunks_exact(layers).zip(next.chunks_exact_mut(layers)) {
                    for (a, other) in row.iter().zip(step.chunks_exact(layers)) {
                        for (o, b) in new.iter_mut().zip(other) {
                            *o += a * b;
                        }
                    }
                }
                std::mem::swap(&mut step, &mut next);
                n *= 2.0;
            }
            for side in 0..2 {
                for (o, l) in out[side * layers..][..layers].iter_mut().zip(&left[side * WIDEST..]) {
                    *o -= l / count as f64;
                }
            }
        }
    });
}

/// The most kinds of layers.
pub const WIDEST: usize = 32;

/// Puts the n layers of (w, v) below the others, which are n steps further up:
/// done = w + T^n done, left = v + T^n (n done + left).
fn join(step: &[Complex], n: f64, w: &[Complex], v: &[Complex], done: &mut [Complex],
        left: &mut [Complex], room: &mut [Complex]) {
    let layers = w.len();
    let (a, b) = room.split_at_mut(layers);
    a.copy_from_slice(done);
    for ((b, d), l) in b.iter_mut().zip(done.iter()).zip(left.iter()) {
        *b = d * n + l;
    }
    done.copy_from_slice(w);
    left.copy_from_slice(v);
    apply(step, a, done);
    apply(step, &b[..layers], left);
}
