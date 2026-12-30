//! Powder rings on an area detector, brought into bins of 2theta and azimuth: `cake` of
//! aperiodic/area.py.

use rayon::prelude::*;

/// The plane of the detector: point (x, y) mm of the image lies at x u + y v + o.
pub struct Plane {
    pub u: [f64; 3],
    pub v: [f64; 3],
    pub o: [f64; 3],
    pub normal: [f64; 3],
    pub depth: f64,
    pub pixel: [f64; 2],
    /// Where the beam meets the detector (mm), and how much farther out things are seen (mm at
    /// 100 mm from there, growing with the square).
    pub beam: [f64; 2],
    pub curve: f64,
}

/// First edge, width and number.
pub type Bins = (f64, f64, usize);

fn unit(p: [f64; 3]) -> [f64; 3] {
    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().recip();
    p.map(|v| v * r)
}

impl Plane {
    /// 2theta and azimuth (degrees, from `start` on) of a point.
    fn angles(&self, mut x: f64, mut y: f64, start: f64) -> (f64, f64) {
        if self.curve != 0.0 {
            let (a, b) = (x - self.beam[0], y - self.beam[1]);
            let part = self.curve * 1e-4 * a.hypot(b);
            x -= part * a;
            y -= part * b;
        }
        let p: [f64; 3] = std::array::from_fn(|k| x * self.u[k] + y * self.v[k] + self.o[k]);
        let mut n = p;
        if self.depth != 0.0 {
            n = unit(p);
            for _ in 0..2 {
                let along: f64 = (0..3).map(|k| n[k] * self.normal[k]).sum();
                n = unit(std::array::from_fn(|k| {
                    p[k] - self.depth * (n[k] - along * self.normal[k])
                }));
            }
        }
        let tth = n[0].hypot(n[1]).atan2(n[2]).to_degrees();
        (tth, (n[1].atan2(n[0]).to_degrees() - start).rem_euclid(360.0))
    }
}

/// out: for each azimuth and 2theta the number of pixels, the sum of their counts and that of
/// the squares.
pub fn cake(
    image: &[f32], cols: usize, used: Option<&[bool]>, plane: &Plane, tth: Bins, azimuth: Bins,
    split: usize, out: &mut [f64],
) {
    let rows = image.len() / cols.max(1);
    let size = tth.2 * azimuth.2 * 3;
    let part = 1.0 / (split * split) as f64;
    let at: Vec<f64> = (0..split).map(|k| (k as f64 + 0.5) / split as f64).collect();
    let threads = rayon::current_num_threads().max(1);
    let band = rows.div_ceil(threads).max(1);
    let sums: Vec<Vec<f64>> = (0..rows.div_ceil(band))
        .into_par_iter()
        .map(|b| {
            let mut sum = vec![0.0; size];
            for row in b * band..((b + 1) * band).min(rows) {
                for col in 0..cols {
                    let k = row * cols + col;
                    if used.is_some_and(|u| !u[k]) {
                        continue;
                    }
                    let value = image[k] as f64;
                    for dy in &at {
                        let y = (row as f64 + dy) * plane.pixel[1];
                        for dx in &at {
                            let (t, a) =
                                plane.angles((col as f64 + dx) * plane.pixel[0], y, azimuth.0);
                            let i = ((t - tth.0) / tth.1).floor();
                            let j = (a / azimuth.1) as usize;
                            if i < 0.0 || i >= tth.2 as f64 || j >= azimuth.2 {
                                continue;
                            }
                            let bin = 3 * (j * tth.2 + i as usize);
                            sum[bin] += part;
                            sum[bin + 1] += part * value;
                            sum[bin + 2] += part * value * value;
                        }
                    }
                }
            }
            sum
        })
        .collect();
    for sum in sums {
        for (o, s) in out.iter_mut().zip(sum) {
            *o += s;
        }
    }
}
