//! Where the reflections of a turning crystal hit the detector, and how the crystal moves while it
//! turns: see `predict` and `_drift` in aperiodic/integrate.py.

type Matrix = [f64; 9];

pub struct Scan {
    /// what the crystal turns about, a unit vector
    pub axis: [f64; 3],
    pub inner: Matrix,
    pub outer: Matrix,
    /// the incident beam, 1/A
    pub beam: [f64; 3],
    /// degrees at the start of the first image, and an image
    pub start: f64,
    pub step: f64,
    /// from the laboratory to pixels along fast and slow and the distance, and the origin there
    pub detector: Matrix,
    pub origin: [f64; 3],
    pub size: [f64; 2],
    pub warp: Option<[f64; 14]>,
}

fn times(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    [0, 3, 6].map(|r| m[r] * v[0] + m[r + 1] * v[1] + m[r + 2] * v[2])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

impl Scan {
    /// Column i, row j and image z where x crosses the sphere closest to the image `near`; not
    /// numbers if it does not.
    pub fn predict(&self, x: [f64; 3], near: f64) -> [f64; 3] {
        let m = &self.outer;
        let back = [0, 1, 2].map(|c| {
            m[c] * self.beam[0] + m[c + 3] * self.beam[1] + m[c + 6] * self.beam[2]
        });
        let y = times(&self.inner, x);
        let along = dot(y, self.axis);
        let across = [0, 1, 2].map(|c| y[c] - along * self.axis[c]);
        let side = cross(self.axis, y);
        let (a, b) = (dot(across, back), dot(side, back));
        let c = -dot(y, y) / 2.0 - along * dot(self.axis, back);
        let size = a.hypot(b);
        if !(c.abs() < size) {
            return [f64::NAN; 3];
        }
        let (half, middle) = ((c / size).acos(), b.atan2(a));
        let round = 360.0 / self.step.abs();
        let [first, second] = [middle - half, middle + half].map(|t| {
            let z = (t.to_degrees() - self.start) / self.step;
            z + round * ((near - z) / round).round_ties_even()
        });
        let (z, t) = if (second - near).abs() < (first - near).abs() {
            (second, middle + half)
        } else {
            (first, middle - half)
        };
        let (sin, cos) = t.sin_cos();
        let turned = [0, 1, 2].map(|c| {
            along * self.axis[c] + cos * across[c] + sin * side[c]
        });
        let ray = times(&self.outer, turned);
        let ray = times(&self.detector, [0, 1, 2].map(|c| ray[c] + self.beam[c]));
        if ray[2] <= 1e-6 {
            return [f64::NAN, f64::NAN, z];
        }
        let t = self.origin[2] / ray[2];
        let (mut i, mut j) = (ray[0] * t - self.origin[0], ray[1] * t - self.origin[1]);
        if let Some(warp) = &self.warp {
            let far = (i / self.size[0] - 0.5).abs() > 1.0 || (j / self.size[1] - 0.5).abs() > 1.0;
            if !far {
                let half = self.size[0].max(self.size[1]) / 2.0;
                let (u, v) = ((i - self.size[0] / 2.0) / half, (j - self.size[1] / 2.0) / half);
                let terms = [u * u, u * v, v * v, u * u * u, u * u * v, u * v * v, v * v * v];
                let bend = |w: &[f64]| w.iter().zip(terms).map(|(a, b)| a * b).sum::<f64>();
                (i, j) = (i + bend(&warp[..7]), j + bend(&warp[7..]));
            }
        }
        [i, j, z]
    }
}

/// What moves during a scan, 5 numbers at each of `m` nodes, as seen by spots: spot k lies between
/// the nodes at[k] and at[k] + 1, the share part[k] of the way.
pub struct Moves<'a> {
    pub m: usize,
    pub at: &'a [usize],
    pub part: &'a [f64],
    /// how i, j and z of each spot follow the five numbers, [n, 3, 5]
    pub slopes: &'a [f64],
    /// what is to be explained, [n, 3]
    pub off: &'a [f64],
}

impl Moves<'_> {
    fn left(&self, k: usize, c: &[f64]) -> [f64; 3] {
        let (at, t) = (self.at[k], self.part[k]);
        let now: [f64; 5] = std::array::from_fn(|p| {
            let c = &c[p * self.m + at..];
            (1.0 - t) * c[0] + t * c[1]
        });
        std::array::from_fn(|x| {
            let row = &self.slopes[15 * k + 5 * x..][..5];
            self.off[3 * k + x] - row.iter().zip(now).map(|(a, b)| a * b).sum::<f64>()
        })
    }

    /// Adds the normal equations for the rows given; far spots hardly count.
    pub fn equations(&self, rows: &[usize], c: &[f64], matrix: &mut [f64], vector: &mut [f64]) {
        let size = 5 * self.m;
        // between two nodes the same numbers count: their 10 x 10 products first
        let mut local = vec![[0f64; 110]; self.m];
        for &k in rows {
            let e = self.left(k, c);
            let w = 1.0 / (1.0 + (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) / 9.0);
            let t = self.part[k];
            let to = &mut local[self.at[k]];
            for x in 0..3 {
                let row = &self.slopes[15 * k + 5 * x..][..5];
                let line: [f64; 10] = std::array::from_fn(|p| {
                    row[p / 2] * if p % 2 == 0 { 1.0 - t } else { t }
                });
                let y = w * self.off[3 * k + x];
                for p in 0..10 {
                    let v = w * line[p];
                    for q in 0..10 {
                        to[10 * p + q] += v * line[q];
                    }
                    to[100 + p] += y * line[p];
                }
            }
        }
        for (at, local) in local.iter().enumerate().take(self.m - 1) {
            let place = |p: usize| p / 2 * self.m + at + p % 2;
            for p in 0..10 {
                for q in 0..10 {
                    matrix[place(p) * size + place(q)] += local[10 * p + q];
                }
                vector[place(p)] += local[100 + p];
            }
        }
    }

    /// How badly the rows given are explained.
    pub fn cost(&self, rows: &[usize], c: &[f64]) -> f64 {
        rows.iter()
            .map(|&k| {
                let e = self.left(k, c);
                ((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) / 9.0).ln_1p()
            })
            .sum()
    }
}
