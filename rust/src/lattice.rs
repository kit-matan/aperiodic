//! Peaks and the lattice they lie on: see aperiodic/peaks.py.

type Point = [f64; 3];

/// How far a number is from a whole one.
fn off(x: f64) -> f64 {
    (x - x.round_ties_even()).abs()
}

fn dot(a: &Point, b: &Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The whole numbers nearest to each h less one of the `shifts`, and which shift it is. A later
/// shift has to be closer than those before by its margin. -1: h is not a number.
pub fn index(h: &[Point], shifts: &[Point], margin: &[f64], within: f64)
             -> (Vec<[i64; 3]>, Vec<i64>, Vec<bool>) {
    let (mut whole, mut which) = (vec![[0; 3]; h.len()], vec![-1; h.len()]);
    let mut close = vec![false; h.len()];
    for (k, h) in h.iter().enumerate() {
        let mut best = f64::INFINITY;
        for (s, (shift, margin)) in shifts.iter().zip(margin).enumerate() {
            let d = [0, 1, 2].map(|c| h[c] - shift[c]);
            let miss = off(d[0]).max(off(d[1])).max(off(d[2]));
            if d.iter().all(|x| x.is_finite()) && miss < best - margin {
                best = miss;
                which[k] = s as i64;
            }
        }
        if let Some(shift) = shifts.get(which[k] as usize) {
            whole[k] = [0, 1, 2].map(|c| (h[c] - shift[c]).round_ties_even() as i64);
        }
        close[k] = best < within;
    }
    (whole, which, close)
}

/// Which of the points lie on a whole one after one of the shifts or its opposite.
pub fn touched(f: &[Point], shifts: &[Point], within: f64) -> Vec<bool> {
    let on = |f: &Point, s: &Point, sign: f64| {
        off(f[0] - sign * s[0]) < within && off(f[1] - sign * s[1]) < within
            && off(f[2] - sign * s[2]) < within
    };
    f.iter().map(|f| shifts.iter().any(|s| on(f, s, 1.0) || on(f, s, -1.0))).collect()
}

/// Moves t to the nearest vector with the most peaks x on whole x.t, by Newton's method with the
/// misfit capped; the share of the weights `w` that then lies within `within` of whole numbers.
/// None if the peaks used do not fix it.
pub fn climb(t: &mut Point, x: &[Point], w: &[f64], within: f64) -> Option<f64> {
    for width in [0.2, 0.12, 0.06, 0.04, 0.04] {
        let (mut n, mut g, mut used) = ([0f64; 6], [0f64; 3], 0);
        for (x, w) in x.iter().zip(w) {
            let p = dot(x, t);
            let d = p - p.round_ties_even();
            if d.abs() < width {
                used += 1;
                let w = w * w;
                let y = x.map(|x| x * w);
                n[0] += y[0] * x[0];
                n[1] += y[0] * x[1];
                n[2] += y[0] * x[2];
                n[3] += y[1] * x[1];
                n[4] += y[1] * x[2];
                n[5] += y[2] * x[2];
                for c in 0..3 {
                    g[c] -= y[c] * d;
                }
            }
        }
        if used < 6 {
            return Some(0.0);
        }
        // Cholesky's method for the 3 x 3 equations
        let a = n[0];
        let (l1, l2) = (n[1] / a, n[2] / a);
        let b = n[3] - l1 * n[1];
        let l3 = (n[4] - l1 * n[2]) / b;
        let c = n[5] - l2 * n[2] - l3 * l3 * b;
        if !(a > 0.0 && b > 1e-9 * n[3] && c > 1e-9 * n[5]) {
            return None;
        }
        let y1 = g[1] - l1 * g[0];
        let z2 = (g[2] - l2 * g[0] - l3 * y1) / c;
        let z1 = y1 / b - l3 * z2;
        let z0 = g[0] / a - l1 * z1 - l2 * z2;
        t[0] += z0;
        t[1] += z1;
        t[2] += z2;
    }
    let on: f64 = x.iter().zip(w).filter(|(x, _)| off(dot(x, t)) < within).map(|(_, w)| w).sum();
    Some(on / w.iter().sum::<f64>())
}
