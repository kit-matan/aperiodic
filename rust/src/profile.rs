//! Pseudo-Voigt peaks at constant wavelength, smeared by the axial divergence: see
//! aperiodic/profile.py for what the numbers mean.

use crate::lanes::{LANES, V, ZERO, exp};
use rayon::prelude::*;

pub struct Peaks<'a> {
    pub x: &'a [f64],
    pub position: &'a [f64],
    pub width: &'a [f64],
    pub eta: &'a [f64],
    /// d width / dG, dL and d eta / dG, dL, a row for each peak; empty without derivatives
    pub slopes: &'a [f64],
    pub first: &'a [i64],
    /// where each peak starts among the elements, and one more
    pub start: &'a [i64],
    /// where the nodes of each peak start, and one more
    pub nodes: &'a [i64],
    /// offset, weight, d offset, d weight for each node
    pub axial: &'a [f64],
    /// for the factor of Berar and Baldinozzi: 1/tan(theta), 1/tan(2theta), the factors of F1 and
    /// of F3, and their derivatives by two theta; empty without
    pub skew: &'a [f64],
}

#[derive(Clone, Copy)]
pub struct Out(pub *mut f64, pub usize);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

#[inline(always)]
fn peak<const F: bool>(p: &Peaks, k: usize, out: Out) {
    const LN2: f64 = std::f64::consts::LN_2;
    let (from, to) = (p.start[k] as usize, p.start[k + 1] as usize);
    let x = &p.x[p.first[k] as usize..][..to - from];
    let axial = &p.axial[4 * p.nodes[k] as usize..4 * p.nodes[k + 1] as usize];
    let (width, eta, at) = (p.width[k], p.eta[k], p.position[k]);
    let lorentz = eta * 2.0 / std::f64::consts::PI / width;
    let gauss = (1.0 - eta) * 2.0 * (LN2 / std::f64::consts::PI).sqrt() / width;
    let (per_eta, per_other) = (2.0 / std::f64::consts::PI / width,
                                2.0 * (LN2 / std::f64::consts::PI).sqrt() / width);
    let inverse = 1.0 / width;
    let derivatives = !p.slopes.is_empty();
    let mut done = 0;
    while done < x.len() {
        let n = LANES.min(x.len() - done);
        let u0 = V::load(&x[done..]) - at;
        let mut sums = [ZERO; 5];
        for node in axial.chunks_exact(4) {
            let u = u0 - node[0];
            let z = u * inverse;
            let s = z * z;
            let tail = V::all(1.0) / s.mul_add::<F>(V::all(4.0), V::all(1.0));
            // beyond, the Gaussian is below 1e-24
            let near = s.min() < 20.0;
            let bell = if near {
                exp::<F>(s * (-4.0 * LN2)).where_less(s, V::all(20.0), ZERO)
            } else {
                ZERO
            };
            let lor = tail * lorentz;
            let gau = bell * gauss;
            let value = lor + gau;
            let w = V::all(node[1]);
            sums[0] = value.mul_add::<F>(w, sums[0]);
            if derivatives {
                let slope = u * (8.0 * inverse * inverse)
                    * (lor * tail).mul_add::<F>(V::all(1.0), gau * LN2);
                let weighed = slope * w;
                sums[1] = sums[1] + weighed;
                sums[4] = weighed.mul_add::<F>(V::all(node[2]),
                                               value.mul_add::<F>(V::all(node[3]), sums[4]));
                let a = s * tail * 8.0 - 1.0;
                let b = s * (8.0 * LN2) - 1.0;
                let wider = lor.mul_add::<F>(a, gau * b) * inverse;
                sums[2] = wider.mul_add::<F>(w, sums[2]);
                sums[3] = (tail * per_eta - bell * per_other).mul_add::<F>(w, sums[3]);
            }
        }
        if derivatives {
            let c = &p.slopes[4 * k..4 * k + 4];
            let (by_width, by_eta) = (sums[2], sums[3]);
            sums[2] = by_width * c[0] + by_eta * c[2];
            sums[3] = by_width * c[1] + by_eta * c[3];
        }
        let mut more = [ZERO; 4];
        if !p.skew.is_empty() {
            let c = &p.skew[6 * k..6 * k + 6];
            let z = u0 * -inverse;
            let s = z * z;
            let bell = exp::<F>(s * -1.0);
            let f = [z * 2.0 * bell, z * (s * 8.0 - 12.0) * bell];
            let factor = f[0] * c[2] + f[1] * c[3] + 1.0;
            let value = sums[0];
            if derivatives {
                let slope = ((s * -4.0 + 2.0) * c[2] + (s * 48.0 - s * s * 16.0 - 12.0) * c[3])
                    * bell * value * inverse;
                let wider = slope * z * -1.0;
                let own = &p.slopes[4 * k..4 * k + 4];
                sums = sums.map(|v| v * factor);
                sums[1] = sums[1] + slope;
                sums[2] = sums[2] + wider * own[0];
                sums[3] = sums[3] + wider * own[1];
                sums[4] = sums[4] + (f[0] * c[4] + f[1] * c[5]) * value;
                more = [f[0] * c[0], f[0] * c[1], f[1] * c[0], f[1] * c[1]].map(|v| v * value);
            } else {
                sums[0] = value * factor;
            }
        }
        let count = match (derivatives, p.skew.is_empty()) {
            (false, _) => 1,
            (_, true) => 5,
            _ => 9,
        };
        for (r, v) in sums.iter().chain(&more).take(count).enumerate() {
            for i in 0..n {
                // SAFETY: the elements of a peak are its own
                unsafe { *out.0.add(r * out.1 + from + done + i) = v.0[i] };
            }
        }
        done += n;
    }
}

fn dispatched(p: &Peaks, k: usize, out: Out) {
    crate::dispatch!(peak(p: &Peaks, k: usize, out: Out))
}

/// Fills the rows of `out` (value, then derivatives by position, G, L and two theta).
pub fn fill(p: &Peaks, out: Out) {
    (0..p.position.len()).into_par_iter().with_min_len(4).for_each(|k| dispatched(p, k, out));
}
