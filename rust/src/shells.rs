//! The electron density of free atoms: sums of n R(r)^2 over their subshells, from tables of R.

use rayon::prelude::*;

/// R of each subshell as polynomials of fifth degree in ln r, on equal steps of it.
pub struct Shells<'a> {
    pub first: f64,
    pub step: f64,
    /// For each step, for each subshell, six coefficients, the highest power first.
    pub pieces: &'a [f64],
    /// Electrons in each subshell.
    pub count: &'a [f64],
    /// Outside of this radius there is nothing.
    pub end: f64,
}

impl Shells<'_> {
    /// The density at a distance r from the nucleus.
    fn at(&self, r: f64) -> f64 {
        // also where r is no number
        if !(r < self.end) {
            return 0.0;
        }
        let wide = 6 * self.count.len();
        let x = (r.ln() - self.first).max(0.0);
        let k = ((x / self.step) as usize).min(self.pieces.len() / wide - 1);
        let t = x - k as f64 * self.step;
        let mut sum = 0.0;
        for (c, n) in self.pieces[k * wide..][..wide].chunks_exact(6).zip(self.count) {
            let value = c[1..].iter().fold(c[0], |v, c| v * t + c);
            sum += n * value * value;
        }
        sum / (4.0 * std::f64::consts::PI)
    }

    /// At each of the distances r.
    pub fn density(&self, r: &[f64], out: &mut [f64]) {
        out.par_chunks_mut(512).zip(r.par_chunks(512)).for_each(|(out, r)| {
            out.iter_mut().zip(r).for_each(|(out, &r)| *out = self.at(r));
        });
    }

    /// Of atoms at `places`, at the points x; atoms farther than `reach` do not count. `unit` is
    /// the length of the tables' unit in that of the places.
    pub fn atoms(&self, x: &[f64], places: &[f64], reach: f64, unit: f64, out: &mut [f64]) {
        out.par_chunks_mut(64).zip(x.par_chunks(3 * 64)).for_each(|(out, x)| {
            for (out, x) in out.iter_mut().zip(x.chunks_exact(3)) {
                let away = |p: &[f64]| (0..3).map(|k| (x[k] - p[k]).powi(2)).sum::<f64>();
                *out = places
                    .chunks_exact(3)
                    .map(away)
                    .filter(|&d| d < reach * reach)
                    .map(|d| self.at(d.sqrt() / unit))
                    .sum();
            }
        });
    }
}
