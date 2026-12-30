//! What one atom adds to the structure factors, and to their derivatives.
//!
//! For every reflection H and every kind of operation (those of one R, and of -R) it sums
//!
//!     E(k) = exp(quad . U(k) + 2 pi i (h . x + m . x4(k) + hq . u(k)))
//!
//! over the nodes k of the modulation, times each row of real weights (the sources). A term adds
//! source * scale * number to a slot: slot 0 is the structure factor itself and slot p + 1 its
//! derivative by parameter p. The scales are 1, 2 pi i times h (3) or hq (3), and the factors of
//! the displacement tensor. In the end come the phases of the alike operations and the form
//! factor. The magnetic part does the same for the three components of the moment along the
//! crystal's axes, which the rotation of the operation then turns. crystal.rs adds up the atoms.

use crate::lanes::{V, ZERO, exp, turn};

pub const SCALES: usize = 13;                // 1, h, hq, quad

pub struct Term {
    pub slot: usize,
    pub source: usize,
    pub scale: usize,
    pub number: f64,
}

/// The nodes of the modulation: `rows` of `count` numbers.
pub struct Nodes {
    pub count: usize,
    /// x4, x5 .. then u if the atom moves
    pub turns: Vec<f64>,
    /// the changes of U, 0 or 6 rows
    pub tensor: Vec<f64>,
    pub sources: Vec<f64>,
}

pub struct Kind {
    pub nodes: usize,
    pub rotation: Vec<f64>,                  // of the indices, D x D
    pub moment: Vec<f64>,                    // of the moments, 3 x 3, or empty
    pub alike: std::ops::Range<usize>,
}

/// What atoms of one kind of lattice have in common.
pub struct Lattice {
    pub dimension: usize,
    pub h: Vec<f64>,
    pub vectors: Vec<f64>,                   // q, one row each
    pub lengths: Vec<f64>,                   // of a*, b*, c*
    pub kinds: Vec<Kind>,
    pub shifts: Vec<f64>,                    // of the operations, D numbers each
    pub opposite: Vec<bool>,                 // it has -R
    pub times: Vec<f64>,                     // time reversal, relative to the first of its kind
}

pub struct Atom {
    pub lattice: usize,
    pub isotropic: bool,
    pub x: Vec<f64>,
    pub mean: Vec<f64>,                      // U
    pub moves: bool,
    pub main_only: bool,                     // not modulated: nothing in the satellites
    pub nodes: Vec<Nodes>,
    pub terms: Vec<Term>,
    pub magnetic: Option<(Vec<Term>, Vec<f64>)>, // slots of the three components one after the
                                             // other, and the real form factor
    pub slots: usize,
    pub first: usize,                        // the place of its first parameter
    pub factor: usize,
    pub share: f64,
}

/// The sums over all atoms for eight reflections.
pub struct Sum {
    pub value: C,
    pub slopes: Vec<C>,
    pub moment: [C; 3],
    pub moment_slopes: Vec<C>,               // three for each parameter
}

pub type C = (V, V);

#[inline(always)]
fn times<const F: bool>(a: C, b: C) -> C {
    (
        a.0.mul_add::<F>(b.0, ZERO - a.1 * b.1),
        a.0.mul_add::<F>(b.1, a.1 * b.0),
    )
}

/// a * same + conj(a) * other
#[inline(always)]
fn together<const F: bool>(a: C, same: C, other: Option<C>) -> C {
    let out = times::<F>(a, same);
    match other {
        None => out,
        Some(other) => {
            let more = times::<F>((a.0, ZERO - a.1), other);
            (out.0 + more.0, out.1 + more.1)
        }
    }
}

#[derive(Default)]
pub struct Work {
    e: Vec<C>,
    sums: Vec<C>,
    slots: Vec<C>,
    magnetic: Vec<C>,
}

#[inline(always)]
fn source_sums<const F: bool>(e: &[C], sources: &[f64], sums: &mut [C]) {
    let n = e.len();
    let mut j = 0;
    while j + 2 <= sums.len() {
        let (a, b) = (&sources[j * n..][..n], &sources[(j + 1) * n..][..n]);
        let (mut p, mut q) = ((ZERO, ZERO), (ZERO, ZERO));
        for k in 0..n {
            let (x, y) = (V::all(a[k]), V::all(b[k]));
            p = (e[k].0.mul_add::<F>(x, p.0), e[k].1.mul_add::<F>(x, p.1));
            q = (e[k].0.mul_add::<F>(y, q.0), e[k].1.mul_add::<F>(y, q.1));
        }
        sums[j] = p;
        sums[j + 1] = q;
        j += 2;
    }
    if j < sums.len() {
        let mut p = (ZERO, ZERO);
        for (e, &w) in e.iter().zip(&sources[j * n..]) {
            let x = V::all(w);
            p = (e.0.mul_add::<F>(x, p.0), e.1.mul_add::<F>(x, p.1));
        }
        sums[j] = p;
    }
}

#[inline(always)]
fn add_terms<const F: bool>(terms: &[Term], sums: &[C], scales: &[V; SCALES], slots: &mut [C]) {
    slots.fill((ZERO, ZERO));
    for t in terms {
        let (s, to) = (sums[t.source], &mut slots[t.slot]);
        if t.scale == 0 {
            let w = V::all(t.number);
            *to = (s.0.mul_add::<F>(w, to.0), s.1.mul_add::<F>(w, to.1));
        } else {
            let w = scales[t.scale] * t.number;
            *to = if t.scale < 7 {               // times i
                (to.0 - s.1 * w, s.0.mul_add::<F>(w, to.1))
            } else {
                (s.0.mul_add::<F>(w, to.0), s.1.mul_add::<F>(w, to.1))
            };
        }
    }
}

/// What the atoms of a lattice share for one kind of operation and eight reflections.
#[derive(Clone)]
pub struct Shared {
    turned: [V; 16],                         // the indices, turned
    shift: [V; 3],                           // the first three with m q added
    satellite: V,
    scales: [V; SCALES],                     // for an anisotropic atom
    phases: [C; 4],                          // +R and -R, then with the time
    several: bool,
}

/// The first `n` rows after `from` of a table with `step` columns; the last one is repeated.
#[inline(always)]
pub fn lane(v: &[f64], step: usize, part: usize, from: usize, n: usize) -> V {
    V(std::array::from_fn(|k| v[(from + k.min(n - 1)) * step + part]))
}

#[inline(always)]
pub fn share<const F: bool>(a: &Lattice, from: usize, n: usize, out: &mut Vec<Shared>) {
    let dim = a.dimension;
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    let mut h = [ZERO; 16];
    for c in 0..dim {
        h[c] = lane(&a.h, dim, c, from, n);
    }
    out.clear();
    for kind in &a.kinds {
        let mut turned = [ZERO; 16];
        for c in 0..dim {
            for r in 0..dim {
                let w = kind.rotation[r * dim + c];
                if w != 0.0 {
                    turned[c] = h[r].mul_add::<F>(V::all(w), turned[c]);
                }
            }
        }
        let satellite = V(std::array::from_fn(|k| {
            turned[3..dim].iter().map(|v| v.0[k].abs()).sum()
        }));
        let mut hq = [turned[0], turned[1], turned[2]];
        for (m, q) in turned[3..dim].iter().zip(a.vectors.chunks_exact(3)) {
            for c in 0..3 {
                hq[c] = m.mul_add::<F>(V::all(q[c]), hq[c]);
            }
        }
        let mut scales = [ZERO; SCALES];
        for c in 0..3 {
            scales[1 + c] = turned[c] * std::f64::consts::TAU;
            scales[4 + c] = hq[c] * std::f64::consts::TAU;
        }
        let s = [hq[0] * a.lengths[0], hq[1] * a.lengths[1], hq[2] * a.lengths[2]];
        for (c, (i, j)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].iter().enumerate() {
            let w = if i == j { -2.0 * pi2 } else { -4.0 * pi2 };
            scales[7 + c] = s[*i] * s[*j] * w;
        }
        let mut phases = [(ZERO, ZERO); 4];
        for op in kind.alike.clone() {
            let v = &a.shifts[op * dim..][..dim];
            let to = a.opposite[op] as usize;
            let mut wave = (V::all(1.0), ZERO);
            if v.iter().any(|&x| x != 0.0) {
                let mut t = ZERO;
                for c in 0..dim {
                    t = h[c].mul_add::<F>(V::all(v[c]), t);
                }
                wave = turn::<F>(t);
            }
            let time = V::all(a.times[op]);
            let p = &mut phases[to];
            *p = (p.0 + wave.0, p.1 + wave.1);
            let p = &mut phases[2 + to];
            *p = (wave.0.mul_add::<F>(time, p.0), wave.1.mul_add::<F>(time, p.1));
        }
        let several = kind.alike.clone().any(|op| a.opposite[op]);
        out.push(Shared { turned, shift: hq, satellite, scales, phases, several });
    }
}

/// Adds the atom to `sum`, for eight reflections. `squares` are those of sin(theta)/lambda,
/// `used` says which parameters need a derivative.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn add<const F: bool>(
    a: &Atom, lattice: &Lattice, shared: &[Shared], squares: V, factor: C, magnetic_factor: V,
    used: &[bool], sum: &mut Sum, work: &mut Work,
) {
    let dim = lattice.dimension;
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    let slots = if sum.slopes.is_empty() { 1 } else { a.slots };
    work.sums.resize(a.nodes[0].sources.len() / a.nodes[0].count, (ZERO, ZERO));
    work.slots.resize(a.slots, (ZERO, ZERO));
    for (kind, share) in lattice.kinds.iter().zip(shared) {
        if a.main_only && share.satellite.min() > 0.0 {
            continue;
        }
        let turned = &share.turned;
        let mut scales = share.scales;
        let quads = if a.isotropic {
            scales[7] = squares * (-8.0 * pi2);
            1
        } else {
            6
        };
        let mut damping = ZERO;
        for c in 0..quads {
            damping = scales[7 + c].mul_add::<F>(V::all(a.mean[c]), damping);
        }
        let mut start = ZERO;
        for c in 0..3 {
            start = turned[c].mul_add::<F>(V::all(a.x[c]), start);
        }
        let nodes = &a.nodes[kind.nodes];
        let count = nodes.count;
        work.e.resize(count, (ZERO, ZERO));
        let still = if nodes.tensor.is_empty() { Some(exp::<F>(damping)) } else { None };
        for k in 0..count {
            let mut t = start;
            for r in 0..dim - 3 {
                t = turned[3 + r].mul_add::<F>(V::all(nodes.turns[r * count + k]), t);
            }
            if a.moves {
                for c in 0..3 {
                    let u = nodes.turns[(dim - 3 + c) * count + k];
                    t = share.shift[c].mul_add::<F>(V::all(u), t);
                }
            }
            let size = match still {
                Some(size) => size,
                None => {
                    let mut e = damping;
                    for c in 0..6 {
                        e = scales[7 + c].mul_add::<F>(V::all(nodes.tensor[c * count + k]), e);
                    }
                    exp::<F>(e)
                }
            };
            let (c, s) = turn::<F>(t);
            work.e[k] = (c * size, s * size);
        }
        if a.main_only && dim > 3 {
            let there = V(std::array::from_fn(|k| (share.satellite.0[k] == 0.0) as u8 as f64));
            for e in &mut work.e {
                *e = (e.0 * there, e.1 * there);
            }
        }
        source_sums::<F>(&work.e, &nodes.sources, &mut work.sums);

        add_terms::<F>(&a.terms, &work.sums, &scales, &mut work.slots);
        let same = times::<F>(share.phases[0], factor);
        let other = share.several.then(|| times::<F>(share.phases[1], factor));
        for (p, &slot) in work.slots[..slots].iter().enumerate() {
            if p > 0 && !used[a.first + p - 1] {
                continue;
            }
            let v = together::<F>(slot, same, other);
            let to = if p == 0 { &mut sum.value } else { &mut sum.slopes[a.first + p - 1] };
            *to = (to.0 + v.0, to.1 + v.1);
        }
        let Some((terms, _)) = &a.magnetic else { continue };
        work.magnetic.resize(3 * a.slots, (ZERO, ZERO));
        add_terms::<F>(terms, &work.sums, &scales, &mut work.magnetic);
        let fm = magnetic_factor;
        let same = (share.phases[2].0 * fm, share.phases[2].1 * fm);
        let other = share.several.then(|| (share.phases[3].0 * fm, share.phases[3].1 * fm));
        for p in 0..slots {
            if p > 0 && !used[a.first + p - 1] {
                continue;
            }
            for c in 0..3 {
                let mut v = (ZERO, ZERO);
                for b in 0..3 {
                    let (w, part) =
                        (V::all(kind.moment[3 * c + b]), work.magnetic[b * a.slots + p]);
                    v = (part.0.mul_add::<F>(w, v.0), part.1.mul_add::<F>(w, v.1));
                }
                let v = together::<F>(v, same, other);
                let to = if p == 0 {
                    &mut sum.moment[c]
                } else {
                    &mut sum.moment_slopes[3 * (a.first + p - 1) + c]
                };
                *to = (to.0 + v.0, to.1 + v.1);
            }
        }
    }
}
