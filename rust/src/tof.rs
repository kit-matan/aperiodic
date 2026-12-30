//! Pseudo-Voigt peaks with a rise and a decay, for time of flight: see aperiodic/profile.py.

use rayon::prelude::*;
use std::f64::consts::{LN_2, PI};

use crate::profile::Out;

/// Taylor series of the two special functions, made by `profile._tables`.
pub struct Tables<'a> {
    /// erfcx about (k + 1/2) / 4, for 0 <= y < 8
    pub erfcx: &'a [f64],
    pub erfcx_terms: usize,
    /// exp(z) E1(z), real and imaginary parts: with 2^k <= max(|x|, |y|) < 2^(k+1), for k = 0 to 5,
    /// the plane from -2 to 2 and 0 to 2, in units of 2^k, is cut into 16 x 8 squares
    pub e1: &'a [f64],
    pub e1_terms: usize,
}

pub const ERFCX_CELLS: usize = 32;
pub const E1_CELLS: usize = 6 * 16 * 8;

pub struct Peaks<'a> {
    pub x: &'a [f64],
    /// position, alpha, beta, width, eta, d width / dG, dL, d eta / dG, dL
    pub peaks: &'a [f64],
    pub first: &'a [i64],
    pub start: &'a [i64],
    pub tables: Tables<'a>,
    pub derivatives: bool,
    /// the rise of the Lorentzian part lies behind the peak, as GSAS-II has it
    pub mirrored: bool,
}

/// exp(y^2) erfc(y) for y >= 0
#[inline(always)]
fn erfcx(t: &Tables, y: f64) -> f64 {
    if y < 8.0 {
        let k = (y * 4.0) as usize;
        let h = y - (k as f64 + 0.5) * 0.25;
        let c = &t.erfcx[k * t.erfcx_terms..(k + 1) * t.erfcx_terms];
        return c.iter().rev().fold(0.0, |sum, &c| sum * h + c);
    }
    let r = 0.5 / (y * y);
    let mut sum = 1.0;
    for k in (1..16).rev() {
        sum = 1.0 - (2 * k - 1) as f64 * r * sum;
    }
    sum / (y * PI.sqrt())
}

/// exp(z) E1(z) for Im z > 0
#[inline(always)]
fn exp_e1(t: &Tables, x: f64, y: f64) -> (f64, f64) {
    let (size, r2) = (x.abs().max(y), x * x + y * y);
    if r2 > 1600.0 {
        let (a, b) = (x / r2, -y / r2);
        let (mut re, mut im) = (1.0, 0.0);
        for k in (1..29).rev() {
            let k = k as f64;
            (re, im) = (1.0 - k * (a * re - b * im), -k * (a * im + b * re));
        }
        return (a * re - b * im, a * im + b * re);
    }
    if size < 1.0 {
        // -gamma - ln z - sum over k of (-z)^k / (k k!), times exp(z)
        let (mut re, mut im) = (0.0, 0.0);
        for k in (1..21).rev() {
            let (by, k) = (1.0 / k as f64, k as f64);
            // sum = -z / k ((1 / k) + sum)
            let a = by + re;
            (re, im) = (-(x * a - y * im) / k, -(x * im + y * a) / k);
        }
        const GAMMA: f64 = 0.577_215_664_901_532_9;
        let (re, im) = (-GAMMA - 0.5 * r2.ln() - re, -y.atan2(x) - im);
        let (s, c) = y.sin_cos();
        let e = x.exp();
        return (e * (c * re - s * im), e * (c * im + s * re));
    }
    let k = ((size.to_bits() >> 52) - 1023) as usize;
    let unit = 0.25 * (1u64 << k) as f64;
    // on an edge the square farther out, since the table has none with max(|x|, |y|) < 2^k
    let (i, j) = (((x.abs() / unit) as usize).min(7), ((y / unit) as usize).min(7));
    let i = if x < 0.0 { 7 - i } else { 8 + i };
    let (hx, hy) = (x - (i as f64 - 7.5) * unit, y - (j as f64 + 0.5) * unit);
    let n = 2 * t.e1_terms;
    let at = ((k * 16 + i) * 8 + j) * n;
    let (mut re, mut im) = (0.0, 0.0);
    for c in t.e1[at..at + n].chunks_exact(2).rev() {
        (re, im) = (re * hx - im * hy + c[0], re * hy + im * hx + c[1]);
    }
    (re, im)
}

/// exp(a t + a^2 s^2 / 2) erfc((a s^2 + t) / (s sqrt 2)) and d/dt, d/da, d/ds, where `bell` is
/// exp(-t^2 / 2 s^2)
#[inline(always)]
fn gaussian(tables: &Tables, t: f64, a: f64, s: f64, bell: f64) -> [f64; 4] {
    let y = (a * s + t / s) * std::f64::consts::FRAC_1_SQRT_2;
    let value = if y < 0.0 {
        2.0 * (a * t + 0.5 * (a * s) * (a * s)).exp() - bell * erfcx(tables, -y)
    } else {
        bell * erfcx(tables, y)
    };
    let g = (2.0 / PI).sqrt() / s * bell;
    [value, a * value - g, (a * s * s + t) * value - s * s * g,
     a * a * s * value - (a * s - t / s) * g]
}

/// -Im exp(z) E1(z) for z = a t + i a h / 2, and d/dt, d/da, d/dh
#[inline(always)]
fn lorentzian(tables: &Tables, t: f64, a: f64, h: f64) -> [f64; 4] {
    let (x, y) = (a * t, 0.5 * a * h);
    let (re, im) = exp_e1(tables, x, y);
    let r2 = x * x + y * y;
    let (sr, si) = (re - x / r2, im + y / r2);
    [-im, -a * si, -(sr * 0.5 * h + si * t), -0.5 * a * sr]
}

#[inline(always)]
fn peak<const F: bool>(p: &Peaks, k: usize, out: Out) {
    let (from, to) = (p.start[k] as usize, p.start[k + 1] as usize);
    let x = &p.x[p.first[k] as usize..][..to - from];
    let &[at, a, b, width, eta, wg, wl, eg, el] = &p.peaks[9 * k..9 * k + 9] else { return };
    let to_sigma = 1.0 / (8.0 * LN_2).sqrt();
    let s = width * to_sigma;
    let norm = a * b / (a + b);
    let (more_a, more_b) = (b / (a * (a + b)), a / (b * (a + b)));
    let mixed = p.derivatives || eta != 0.0;
    for (i, &x) in x.iter().enumerate() {
        let t = x - at;
        let bell = (-0.5 * (t / s) * (t / s)).exp();
        let left = gaussian(&p.tables, t, a, s, bell);
        let right = gaussian(&p.tables, -t, b, s, bell);
        let join = |l: [f64; 4], r: [f64; 4], by: f64, width: f64| {
            [by * (l[0] + r[0]), by * (l[1] - r[1]), by * l[2], by * r[2],
             by * width * (l[3] + r[3])]
        };
        let gau = join(left, right, norm / 2.0, to_sigma);
        let lor = if mixed {
            let mut left = lorentzian(&p.tables, if p.mirrored { -t } else { t }, a, width);
            if p.mirrored {
                left[1] = -left[1];
            }
            join(left, lorentzian(&p.tables, -t, b, width), norm / PI, 1.0)
        } else {
            [0.0; 5]
        };
        let sum = |k: usize| eta * lor[k] + (1.0 - eta) * gau[k];
        let value = sum(0);
        // SAFETY: the elements of a peak are its own
        let put = |row: usize, v: f64| unsafe { *out.0.add(row * out.1 + from + i) = v };
        put(0, value);
        if p.derivatives {
            let (by_width, by_eta) = (sum(4), lor[0] - gau[0]);
            put(1, -sum(1));
            put(2, sum(2) + value * more_a);
            put(3, sum(3) + value * more_b);
            put(4, by_width * wg + by_eta * eg);
            put(5, by_width * wl + by_eta * el);
        }
    }
}

fn dispatched(p: &Peaks, k: usize, out: Out) {
    crate::dispatch!(peak(p: &Peaks, k: usize, out: Out))
}

/// Fills the rows of `out`: value, then derivatives by position, alpha, beta, G and L.
pub fn fill(p: &Peaks, out: Out) {
    (0..p.first.len()).into_par_iter().for_each(|k| dispatched(p, k, out));
}
