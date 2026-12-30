//! The transmission of a crystal of known shape: the mean of exp(-mu (way in + way out)).

use rayon::prelude::*;

use crate::dispatch;
use crate::lanes::{LANES, V, exp};

/// A body between planes, and inside a sphere or an endless cylinder about the origin.
pub struct Body<'a> {
    /// Unit vectors out of the faces, and how far the origin is from each.
    pub normal: &'a [[f64; 3]],
    pub distance: &'a [f64],
    /// The two or three axes across which the body is round.
    pub round: &'a [[f64; 3]],
    pub radius: f64,
}

/// Points in the body in blocks of eight: how far each is inside every face, its coordinates on
/// the round axes, radius^2 less their squares, and its weight.
struct Points {
    inside: Vec<V>,
    across: Vec<V>,
    left: Vec<V>,
    weight: Vec<V>,
}

fn dot(a: &[f64; 3], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// For rays that come from `source` and leave along `beam`, both unit vectors away from the
/// crystal; `points` with their weights are spread over it.
pub fn transmission(body: &Body, mu: f64, points: &[f64], weight: &[f64], source: &[f64],
                    beam: &[f64], out: &mut [f64]) {
    let mut all = Points { inside: vec![], across: vec![], left: vec![], weight: vec![] };
    for start in (0..weight.len()).step_by(LANES) {
        // what fills the last block has no weight
        let point = |k: usize| &points[3 * (start + k).min(weight.len() - 1)..][..3];
        let block = |f: &dyn Fn(&[f64]) -> f64| V(std::array::from_fn(|k| f(point(k))));
        for (n, d) in body.normal.iter().zip(body.distance) {
            all.inside.push(block(&|x| d - dot(n, x)));
        }
        for axis in body.round {
            all.across.push(block(&|x| dot(axis, x)));
        }
        all.left.push(block(&|x| {
            body.radius.powi(2) - body.round.iter().map(|a| dot(a, x).powi(2)).sum::<f64>()
        }));
        all.weight.push(V(std::array::from_fn(|k| weight.get(start + k).copied().unwrap_or(0.0))));
    }
    out.par_iter_mut()
        .zip(source.par_chunks_exact(3).zip(beam.par_chunks_exact(3)))
        .for_each(|(out, (source, beam))| {
            let rays = [Ray::new(body, source), Ray::new(body, beam)];
            let (rays, points) = (&rays, &all);
            dispatch!(mean(rays: &[Ray; 2], mu: f64, points: &Points, out: &mut f64))
        });
}

/// What a direction needs: 1 / its share along each face, and its parts on the round axes.
struct Ray {
    faces: Vec<(usize, f64)>,
    along: Vec<f64>,
    size: f64,
}

impl Ray {
    fn new(body: &Body, v: &[f64]) -> Ray {
        let along: Vec<f64> = body.round.iter().map(|a| dot(a, v)).collect();
        Ray {
            faces: (0..body.normal.len())
                .map(|k| (k, dot(&body.normal[k], v)))
                .filter(|f| f.1 > 1e-9)
                .map(|(k, c)| (k, 1.0 / c))
                .collect(),
            size: along.iter().map(|v| v * v).sum::<f64>().max(1e-12),
            along,
        }
    }

    /// The way from each point of block `b` to the surface.
    #[inline(always)]
    fn way<const F: bool>(&self, points: &Points, b: usize, planes: usize) -> V {
        let mut out = V::all(f64::INFINITY);
        for &(k, c) in &self.faces {
            let way = points.inside[b * planes + k] * c;
            out = way.where_less(way, out, out);
        }
        if !self.along.is_empty() {
            let mut p = V::all(0.0);
            for (k, &c) in self.along.iter().enumerate() {
                p = points.across[b * self.along.len() + k].mul_add::<F>(V::all(c), p);
            }
            let square = p.mul_add::<F>(p, points.left[b] * self.size);
            let root = V(std::array::from_fn(|k| square.0[k].max(0.0).sqrt()));
            let way = (root - p) * (1.0 / self.size);
            out = way.where_less(way, out, out);
        }
        out
    }
}

#[inline(always)]
fn mean<const F: bool>(rays: &[Ray; 2], mu: f64, points: &Points, out: &mut f64) {
    let planes = points.inside.len() / points.weight.len().max(1);
    let mut sum = V::all(0.0);
    for (k, &weight) in points.weight.iter().enumerate() {
        let way = rays[0].way::<F>(points, k, planes) + rays[1].way::<F>(points, k, planes);
        sum = exp::<F>(way * -mu).mul_add::<F>(weight, sum);
    }
    *out = sum.0.iter().sum();
}
