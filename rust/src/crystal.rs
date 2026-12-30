//! All atoms of a structure: its structure factors, or its intensities and their derivatives by the
//! free parameters. Eight reflections go through all steps before the next eight, so that nothing
//! large is kept.

use crate::atom::{self, Atom, C, Lattice, Shared, Sum, Work, lane};
use crate::lanes::{LANES, V, ZERO};
use rayon::prelude::*;

pub struct Crystal {
    pub count: usize,                        // of the reflections
    pub width: usize,                        // the number of parameters
    pub squares: Vec<f64>,                   // of sin(theta)/lambda
    pub lattices: Vec<Lattice>,
    pub factors: Vec<Vec<f64>>,              // form factors, complex
    pub atoms: Vec<Atom>,
}

/// Arrays of complex numbers, a row for each reflection, or null.
#[derive(Clone, Copy)]
pub struct Factors {
    pub value: *mut f64,
    pub slopes: *mut f64,
    pub moment: *mut f64,
    pub moment_slopes: *mut f64,
}
unsafe impl Send for Factors {}
unsafe impl Sync for Factors {}

/// A sparse matrix by columns, the parameters by the free ones.
pub struct Columns<'a> {
    pub values: &'a [f64],
    pub rows: &'a [i32],
    pub start: &'a [i32],
}

/// The intensities, and their derivatives by the free parameters or null.
#[derive(Clone, Copy)]
pub struct Intensities<'a> {
    pub value: *mut f64,
    pub slopes: *mut f64,
    pub columns: Option<&'a Columns<'a>>,
    pub directions: &'a [f64],               // of the scattering vectors, or empty
    pub besides: &'a [f64],                  // what else scatters, complex, or empty
}
unsafe impl Send for Intensities<'_> {}
unsafe impl Sync for Intensities<'_> {}

#[derive(Clone, Copy)]
pub enum Out<'a> {
    Factors(Factors),
    Intensities(Intensities<'a>),
}

/// Adds the first `n` lanes of a complex number to a column of `out`, whose rows lie `row` complex
/// numbers apart.
#[inline(always)]
unsafe fn store(out: *mut f64, row: usize, n: usize, v: C) {
    for k in 0..n {
        unsafe {
            let to = out.add(2 * k * row);
            *to += v.0.0[k];
            *to.add(1) += v.1.0[k];
        }
    }
}

/// conj(a) b + a conj(b)
#[inline(always)]
fn twice<const F: bool>(a: C, b: C) -> V {
    a.0.mul_add::<F>(b.0, a.1 * b.1) * 2.0
}

#[inline(always)]
unsafe fn keep(out: Factors, width: usize, from: usize, n: usize, sum: &Sum) {
    unsafe {
        store(out.value.add(2 * from), 1, n, sum.value);
        for (p, &v) in sum.slopes.iter().enumerate() {
            store(out.slopes.add(2 * (from * width + p)), width, n, v);
        }
        if out.moment.is_null() {
            return;
        }
        for c in 0..3 {
            store(out.moment.add(2 * (3 * from + c)), 3, n, sum.moment[c]);
        }
        for (k, &v) in sum.moment_slopes.iter().enumerate() {
            let at = (3 * from + k % 3) * width + k / 3;
            store(out.moment_slopes.add(2 * at), 3 * width, n, v);
        }
    }
}

#[inline(always)]
unsafe fn square<const F: bool>(out: Intensities, from: usize, n: usize, sum: &Sum,
                                used: &[bool], by: &mut [V]) {
    let mut f = sum.value;
    if !out.besides.is_empty() {
        f = (f.0 + lane(out.besides, 2, 0, from, n), f.1 + lane(out.besides, 2, 1, from, n));
    }
    let mut value = f.0.mul_add::<F>(f.0, f.1 * f.1);
    let mut m = sum.moment;
    let magnetic = !out.directions.is_empty();
    if magnetic {                            // only what is perpendicular to Q scatters
        let k: [V; 3] = std::array::from_fn(|c| lane(out.directions, 3, c, from, n));
        let mut along = (ZERO, ZERO);
        for c in 0..3 {
            along = (m[c].0.mul_add::<F>(k[c], along.0), m[c].1.mul_add::<F>(k[c], along.1));
        }
        for c in 0..3 {
            m[c] = (m[c].0 - along.0 * k[c], m[c].1 - along.1 * k[c]);
            value = value + m[c].0.mul_add::<F>(m[c].0, m[c].1 * m[c].1);
        }
    }
    for k in 0..n {
        unsafe { *out.value.add(from + k) = value.0[k] };
    }
    let Some(columns) = out.columns else { return };
    for (p, by) in by.iter_mut().enumerate() {
        if !used[p] {
            continue;
        }
        *by = twice::<F>(f, sum.slopes[p]);
        if magnetic {
            for c in 0..3 {
                *by = *by + twice::<F>(m[c], sum.moment_slopes[3 * p + c]);
            }
        }
    }
    let width = columns.start.len() - 1;
    for j in 0..width {
        let mut v = ZERO;
        for k in columns.start[j] as usize..columns.start[j + 1] as usize {
            v = by[columns.rows[k] as usize].mul_add::<F>(V::all(columns.values[k]), v);
        }
        for k in 0..n {
            unsafe { *out.slopes.add((from + k) * width + j) = v.0[k] };
        }
    }
}

#[inline(always)]
fn chunk<const F: bool>(c: &Crystal, from: usize, to: usize, used: &[bool], out: Out) {
    let magnetic = c.atoms.iter().any(|a| a.magnetic.is_some());
    let derivatives = !used.is_empty();
    let size = if derivatives { c.width } else { 0 };
    let zero = (ZERO, ZERO);
    let mut sum = Sum {
        value: zero,
        slopes: vec![zero; size],
        moment: [zero; 3],
        moment_slopes: vec![zero; if magnetic { 3 * size } else { 0 }],
    };
    let (mut work, mut by) = (Work::default(), vec![ZERO; size]);
    let mut shared: Vec<Vec<Shared>> = vec![Vec::new(); c.lattices.len()];
    let mut at = from;
    while at < to {
        let n = LANES.min(to - at);
        for (lattice, shared) in c.lattices.iter().zip(&mut shared) {
            atom::share::<F>(lattice, at, n, shared);
        }
        sum.value = zero;
        sum.moment = [zero; 3];
        sum.slopes.fill(zero);
        sum.moment_slopes.fill(zero);
        let squares = lane(&c.squares, 1, 0, at, n);
        for a in &c.atoms {
            let f = &c.factors[a.factor];
            let factor = (lane(f, 2, 0, at, n) * a.share, lane(f, 2, 1, at, n) * a.share);
            let fm = a.magnetic.as_ref().map_or(ZERO, |(_, f)| lane(f, 1, 0, at, n));
            atom::add::<F>(a, &c.lattices[a.lattice], &shared[a.lattice], squares, factor, fm,
                           used, &mut sum, &mut work);
        }
        // SAFETY: the rows at .. at + n are only this thread's, and the arrays have them
        unsafe {
            match out {
                Out::Factors(out) => keep(out, c.width, at, n, &sum),
                Out::Intensities(out) => square::<F>(out, at, n, &sum, used, &mut by),
            }
        }
        at += n;
    }
}

fn dispatched(c: &Crystal, from: usize, to: usize, used: &[bool], out: Out) {
    crate::dispatch!(chunk(c: &Crystal, from: usize, to: usize, used: &[bool], out: Out))
}

/// `used` says which parameters need a derivative; it is empty where there are none at all.
pub fn run(c: &Crystal, used: &[bool], out: Out) {
    let load: usize = c.atoms.iter().map(|a| {
        let nodes = a.nodes.iter().map(|v| v.count).max().unwrap_or(1);
        c.lattices[a.lattice].kinds.len() * (nodes * (20 + a.terms.len()) + 4 * a.slots + 40)
    }).sum();
    // so many reflections at a time that a thread is worth its start
    let size = (400_000 / load.max(1)).clamp(1, 64) * LANES;
    if c.count <= size {
        return dispatched(c, 0, c.count, used, out);
    }
    (0..c.count.div_ceil(size)).into_par_iter().for_each(|k| {
        dispatched(c, k * size, c.count.min((k + 1) * size), used, out);
    });
}
