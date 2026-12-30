//! Sums of waves at single points: densities, and their slopes and curvatures.

use rayon::prelude::*;

use crate::dispatch;
use crate::lanes::{turn, LANES, V, ZERO};

/// Waves c exp(-2 pi i k.x), eight side by side: `dim` vectors of the components of k, then two of
/// the real and imaginary parts of c. Those of a group are together, filled up with nothing.
pub struct Waves {
    dim: usize,
    blocks: Vec<V>,
    start: Vec<usize>,                       // the blocks of each group, and the end
}

impl Waves {
    /// `k` has `dim` numbers for each wave, `c` two; `start`: the first wave of each group.
    pub fn new(dim: usize, k: &[f64], c: &[f64], start: &[usize]) -> Waves {
        let (mut blocks, mut first) = (Vec::new(), vec![0]);
        for group in start.windows(2) {
            for from in (group[0]..group[1]).step_by(LANES) {
                let at = blocks.len();
                blocks.resize(at + dim + 2, ZERO);
                for w in from..group[1].min(from + LANES) {
                    for a in 0..dim {
                        blocks[at + a].0[w - from] = k[w * dim + a];
                    }
                    for part in 0..2 {
                        blocks[at + dim + part].0[w - from] = c[2 * w + part];
                    }
                }
            }
            first.push(blocks.len() / (dim + 2));
        }
        Waves { dim, blocks, start: first }
    }

    /// The real and imaginary parts of the waves of a block at x
    #[inline(always)]
    fn at<const F: bool>(&self, block: &[V], x: &[f64]) -> (V, V) {
        let mut phase = ZERO;
        for (k, &x) in block.iter().zip(x) {
            phase = k.mul_add::<F>(V::all(x), phase);
        }
        let (cos, sin) = turn::<F>(phase);
        let (re, im) = (block[self.dim], block[self.dim + 1]);
        (re * cos + im * sin, im * cos - re * sin)
    }
}

fn sum(v: V) -> f64 {
    v.0.iter().sum()
}

/// For each point of `x`, the sum of each group: two numbers.
pub fn groups(waves: &Waves, x: &[f64], out: &mut [f64]) {
    let size = 2 * (waves.start.len() - 1);
    if size == 0 {
        return;
    }
    out.par_chunks_exact_mut(size).zip(x.par_chunks_exact(waves.dim)).for_each(|(out, x)| {
        dispatch!(sums(waves: &Waves, x: &[f64], out: &mut [f64]))
    });
}

#[inline(always)]
fn sums<const F: bool>(waves: &Waves, x: &[f64], out: &mut [f64]) {
    let size = waves.dim + 2;
    for (group, out) in waves.start.windows(2).zip(out.chunks_exact_mut(2)) {
        let (mut re, mut im) = (ZERO, ZERO);
        for block in waves.blocks[group[0] * size..group[1] * size].chunks_exact(size) {
            let (a, b) = waves.at::<F>(block, x);
            re = re + a;
            im = im + b;
        }
        (out[0], out[1]) = (sum(re), sum(im));
    }
}

/// For each point of `x`, the real part of the sum of all waves, its `dim` slopes and its
/// `dim` x `dim` second derivatives.
pub fn slopes(waves: &Waves, x: &[f64], out: &mut [f64]) {
    let size = 1 + waves.dim + waves.dim * waves.dim;
    out.par_chunks_exact_mut(size).zip(x.par_chunks_exact(waves.dim)).for_each(|(out, x)| {
        dispatch!(point(waves: &Waves, x: &[f64], out: &mut [f64]))
    });
}

#[inline(always)]
fn point<const F: bool>(waves: &Waves, x: &[f64], out: &mut [f64]) {
    const MOST: usize = 6;
    let dim = waves.dim;
    let (mut value, mut first, mut second) = (ZERO, [ZERO; MOST], [[ZERO; MOST]; MOST]);
    for block in waves.blocks.chunks_exact(dim + 2) {
        let (re, im) = waves.at::<F>(block, x);
        value = value + re;
        for a in 0..dim {
            first[a] = block[a].mul_add::<F>(im, first[a]);
            let by = block[a] * re;
            for b in a..dim {
                second[a][b] = block[b].mul_add::<F>(by, second[a][b]);
            }
        }
    }
    let tau = std::f64::consts::TAU;
    out[0] = sum(value);
    for a in 0..dim {
        out[1 + a] = tau * sum(first[a]);
        for b in a..dim {
            let v = -tau * tau * sum(second[a][b]);
            out[1 + dim + a * dim + b] = v;
            out[1 + dim + b * dim + a] = v;
        }
    }
}
