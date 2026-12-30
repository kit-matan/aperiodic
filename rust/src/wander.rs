//! Reverse Monte Carlo: random moves of the atoms of a box, kept or not by how its scattering
//! compares with the measured curves. See `Walk` of bigbox.py, which has the same in NumPy.

use std::f64::consts::TAU;

pub struct Atoms<'a> {
    pub x: &'a mut [f64], // fractions of the box, (atoms, 3)
    pub kind: &'a [i64],
    pub direct: &'a [f64], // the edges of the box in rows
    pub pair: &'a [i64],   // (elements, elements)
    pub step: f64,
    pub bins: usize,
    pub closest: &'a [f64],
}

pub struct Data<'a> {
    pub h: &'a mut [f64],
    pub columns: &'a [f32], // (bins of all pairs, short curves)
    pub f: &'a mut [f64],   // structure factors, (reflections, 2)
    pub waves: &'a [i64],
    pub of: &'a [i64],
    pub turns: &'a [f64],   // (waves, 4)
    pub factors: &'a [f64], // (elements, reflections)
    pub rows: &'a [f32],    // (reflections, short patterns)
}

pub struct Fit<'a> {
    pub m: &'a mut [f64],
    pub target: &'a [f64],
    pub ends: &'a [i64],
    pub scale: &'a mut [f64],
    pub span: &'a [f64],
    pub refit: usize,
    pub since: usize,
}

pub struct Ties<'a> {
    pub pairs: &'a [i64],
    pub bond: &'a [f64], // least, greatest, D, a, r0
    pub triples: &'a [i64],
    pub angle: &'a [f64], // K, cos0
}

pub struct Movers<'a> {
    pub start: &'a [i64],
    pub members: &'a [i64],
    pub shift: &'a [f64],
    pub turn: &'a [f64],
    pub swap: (&'a [i64], &'a [i64]),
    pub share: f64,
}

type Vector = [f64; 3];
type Matrix = [Vector; 3];

/// v @ m, for v in a row
fn by(v: Vector, m: &Matrix) -> Vector {
    std::array::from_fn(|k| v[0] * m[0][k] + v[1] * m[1][k] + v[2] * m[2][k])
}

fn inverse(m: &Matrix) -> Matrix {
    let minor = |i: usize, j: usize| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let det = (0..3).map(|j| m[0][j] * minor(0, j)).sum::<f64>();
    std::array::from_fn(|i| std::array::from_fn(|j| minor(j, i) / det))
}

/// A point in a ball from three numbers between 0 and 1.
fn in_ball(u: &[f64], radius: f64) -> Vector {
    let (r, z, phi) = (radius * u[0].cbrt(), 1.0 - 2.0 * u[1], TAU * u[2]);
    let s = (1.0 - z * z).max(0.0).sqrt();
    [r * (s * phi.cos()), r * (s * phi.sin()), r * z]
}

/// v turned about w by |w|
fn turned(v: Vector, w: Vector) -> Vector {
    let angle = dot(w, w).sqrt();
    if angle < 1e-12 {
        return v;
    }
    let n = w.map(|a| a / angle);
    let cross = [
        n[1] * v[2] - n[2] * v[1],
        n[2] * v[0] - n[0] * v[2],
        n[0] * v[1] - n[1] * v[0],
    ];
    let (s, c) = angle.sin_cos();
    let along = dot(n, v) * (1.0 - c);
    std::array::from_fn(|k| v[k] * c + cross[k] * s + n[k] * along)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Squares of the shortest distances from p to every atom.
#[inline(always)]
fn squares<const F: bool>(at: &[Vec<f64>; 3], p: &Vector, m: &Matrix, out: &mut [f64]) {
    let n = out.len();
    let (x, y, z) = (&at[0][..n], &at[1][..n], &at[2][..n]);
    for i in 0..n {
        let (a, b, c) = (x[i] - p[0], y[i] - p[1], z[i] - p[2]);
        let a = a - a.round_ties_even();
        let b = b - b.round_ties_even();
        let c = c - c.round_ties_even();
        let u = a * m[0][0] + b * m[1][0] + c * m[2][0];
        let v = a * m[0][1] + b * m[1][1] + c * m[2][1];
        let w = a * m[0][2] + b * m[1][2] + c * m[2][2];
        out[i] = u * u + v * v + w * w;
    }
}

fn distances(at: &[Vec<f64>; 3], p: &Vector, m: &Matrix, out: &mut [f64]) {
    crate::dispatch!(squares(at: &[Vec<f64>; 3], p: &Vector, m: &Matrix, out: &mut [f64]))
}

/// out += the rows of `matrix` times what is not zero in `by`
#[inline(always)]
fn sum_rows<const F: bool>(matrix: &[f32], by: &[f32], out: &mut [f32]) {
    let n = out.len();
    let mut found = [(0usize, 0.0f32); 4];
    let mut count = 0;
    let add = |found: &[(usize, f32)], out: &mut [f32]| {
        for &(i, v) in found {
            for (o, a) in out.iter_mut().zip(&matrix[i * n..(i + 1) * n]) {
                *o = if F { a.mul_add(v, *o) } else { *o + a * v };
            }
        }
    };
    for (i, &v) in by.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        found[count] = (i, v);
        count += 1;
        if count < 4 {
            continue;
        }
        count = 0;
        let [a, b, c, d] = found.map(|(i, _)| &matrix[i * n..(i + 1) * n]);
        let v = found.map(|(_, v)| v);
        for (k, o) in out.iter_mut().enumerate() {
            *o = if F {
                d[k].mul_add(v[3], c[k].mul_add(v[2], b[k].mul_add(v[1], a[k].mul_add(v[0], *o))))
            } else {
                *o + a[k] * v[0] + b[k] * v[1] + c[k] * v[2] + d[k] * v[3]
            };
        }
    }
    add(&found[..count], out);
}

fn add_rows(matrix: &[f32], by: &[f32], out: &mut [f32]) {
    if !out.is_empty() {
        crate::dispatch!(sum_rows(matrix: &[f32], by: &[f32], out: &mut [f32]))
    }
}

/// For each atom the numbers of the ties it is in: (starts, numbers).
fn found_in(list: &[i64], width: usize, atoms: usize) -> (Vec<usize>, Vec<usize>) {
    let mut start = vec![0; atoms + 1];
    for &i in list {
        start[i as usize + 1] += 1;
    }
    for i in 0..atoms {
        start[i + 1] += start[i];
    }
    let (mut next, mut out) = (start.clone(), vec![0; list.len()]);
    for (k, &i) in list.iter().enumerate() {
        out[next[i as usize]] = k / width;
        next[i as usize] += 1;
    }
    (start, out)
}

/// The phases exp(2 pi i k x) for k = 0, 1, ... along each axis.
struct Powers {
    table: [Vec<(f64, f64)>; 3],
}

impl Powers {
    fn new(waves: &[i64]) -> Powers {
        let top = |a: usize| {
            waves.iter().skip(a).step_by(3).map(|k| k.unsigned_abs() as usize).max().unwrap_or(0)
        };
        Powers { table: std::array::from_fn(|a| vec![(1.0, 0.0); top(a) + 1]) }
    }
    fn set(&mut self, x: Vector) {
        for (row, v) in self.table.iter_mut().zip(x) {
            let (s, c) = (TAU * v).sin_cos();
            for k in 1..row.len() {
                // every sixteenth afresh, so that no error grows
                row[k] = if k % 16 == 0 {
                    let (s, c) = (TAU * k as f64 * v).sin_cos();
                    (c, s)
                } else {
                    let (a, b) = row[k - 1];
                    (a * c - b * s, a * s + b * c)
                };
            }
        }
    }
    #[inline(always)]
    fn at(&self, k: &[i64]) -> (f64, f64) {
        let one = |axis: usize| {
            let (c, s) = self.table[axis][k[axis].unsigned_abs() as usize];
            if k[axis] < 0 { (c, -s) } else { (c, s) }
        };
        let (a, b, c) = (one(0), one(1), one(2));
        let d = (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        (d.0 * c.0 - d.1 * c.1, d.0 * c.1 + d.1 * c.0)
    }
}

struct Walk<'a> {
    atoms: Atoms<'a>,
    data: Data<'a>,
    fit: Fit<'a>,
    ties: Ties<'a>,
    direct: Matrix,
    at: [Vec<f64>; 3], // x of each atom, then y, then z
    inside: Vec<bool>,
    before: Vec<f64>,
    after: Vec<f64>,
    change: Vec<f32>, // of h
    ahead: Vec<f32>,  // of m
    m: Vec<f64>,
    f: Vec<f64>,
    rise: Vec<f32>, // of the intensities
    bonds: (Vec<usize>, Vec<usize>),
    angles: (Vec<usize>, Vec<usize>),
    powers: Powers,
    cost: f64,
}

impl Walk<'_> {
    fn place(&mut self, i: usize, x: Vector) {
        for k in 0..3 {
            self.at[k][i] = x[k];
        }
    }
    fn position(&self, i: usize) -> Vector {
        std::array::from_fn(|k| self.at[k][i])
    }
    fn between(&self, i: usize, j: usize) -> Vector {
        let (a, b) = (self.position(i), self.position(j));
        by(std::array::from_fn(|k| b[k] - a[k] - (b[k] - a[k]).round_ties_even()), &self.direct)
    }

    fn cost_of(&self, m: &[f64]) -> f64 {
        let ends = self.fit.ends.windows(2).zip(&*self.fit.scale);
        ends.map(|(e, s)| {
            let part = e[0] as usize..e[1] as usize;
            let both = m[part.clone()].iter().zip(&self.fit.target[part]);
            both.map(|(m, t)| (s * m - t).powi(2)).sum::<f64>()
        })
        .sum()
    }

    fn fit_scales(&mut self) {
        for (k, e) in self.fit.ends.windows(2).enumerate() {
            let (low, high) = (self.fit.span[2 * k], self.fit.span[2 * k + 1]);
            if high > low {
                let part = e[0] as usize..e[1] as usize;
                let (m, t) = (&self.fit.m[part.clone()], &self.fit.target[part]);
                let up: f64 = m.iter().zip(t).map(|(a, b)| a * b).sum();
                let square: f64 = m.iter().map(|a| a * a).sum();
                self.fit.scale[k] = (up / square).max(low).min(high);
            }
        }
        self.cost = self.cost_of(self.fit.m);
    }

    /// How far each of these bonds is outside its limits, and the energy of all.
    fn state(&self, bonds: &[usize], angles: &[usize], outside: &mut Vec<f64>) -> f64 {
        let mut energy = 0.0;
        outside.clear();
        for &k in bonds {
            let ends = &self.ties.pairs[2 * k..];
            let v = self.between(ends[0] as usize, ends[1] as usize);
            let (r, t) = (dot(v, v).sqrt(), &self.ties.bond[5 * k..]);
            outside.push((t[0] - r).max(r - t[1]).max(0.0));
            energy += t[2] * (1.0 - (-t[3] * (r - t[4])).exp()).powi(2);
        }
        for &k in angles {
            let (ends, t) = (&self.ties.triples[3 * k..], &self.ties.angle[2 * k..]);
            let u = self.between(ends[0] as usize, ends[1] as usize);
            let v = self.between(ends[0] as usize, ends[2] as usize);
            let cos = dot(u, v) / (dot(u, u) * dot(v, v)).sqrt();
            energy += 0.5 * t[0] * (cos - t[1]).powi(2);
        }
        energy
    }

    /// The pairs that one atom had and will have; false if it comes too close to another.
    fn count(&mut self, i: usize, old: &Vector, new: &Vector) -> bool {
        distances(&self.at, old, &self.direct, &mut self.before);
        distances(&self.at, new, &self.direct, &mut self.after);
        let (kinds, bins) = (self.atoms.kind, self.atoms.bins);
        let n = (self.atoms.closest.len() as f64).sqrt() as usize;
        let row = kinds[i] as usize * n;
        let (closest, pair) =
            (&self.atoms.closest[row..row + n], &self.atoms.pair[row..row + n]);
        for (j, &kind) in kinds.iter().enumerate() {
            let (b, a, least) = (self.before[j], self.after[j], closest[kind as usize]);
            if a < least * least && a < b && !self.inside[j] {
                return false;
            }
        }
        for (j, &kind) in kinds.iter().enumerate() {
            if self.inside[j] {
                continue;
            }
            let first = pair[kind as usize] as usize * bins;
            for (square, sign) in [(self.before[j], -1.0), (self.after[j], 1.0)] {
                let bin = (square.sqrt() / self.atoms.step) as usize;
                if bin < bins {
                    self.change[first + bin] += sign;
                }
            }
        }
        true
    }

    fn scatter(&mut self, kind: usize, x: Vector, sign: f64) {
        let n = self.f.len() / 2;
        let factors = &self.data.factors[kind * n..(kind + 1) * n];
        self.powers.set(x);
        let waves = self.data.waves.chunks_exact(3).zip(self.data.turns.chunks_exact(4));
        for ((k, t), &of) in waves.zip(self.data.of) {
            let (c, s) = self.powers.at(k);
            let by = sign * factors[of as usize];
            // t e + b conj(e)
            self.f[2 * of as usize] += by * (t[0] * c - t[1] * s + t[2] * c + t[3] * s);
            self.f[2 * of as usize + 1] += by * (t[0] * s + t[1] * c - t[2] * s + t[3] * c);
        }
    }

    /// 1: the move is made; 0: it is not; -1: it is against the limits.
    fn attempt(&mut self, members: &[usize], new: &[Vector], chance: f64) -> i32 {
        let old: Vec<Vector> = members.iter().map(|&i| self.position(i)).collect();
        self.change.fill(0.0);
        members.iter().for_each(|&i| self.inside[i] = true);
        let free = (0..members.len()).all(|k| self.count(members[k], &old[k], &new[k]));
        members.iter().for_each(|&i| self.inside[i] = false);
        if !free {
            return -1;
        }
        let gather = |(start, list): &(Vec<usize>, Vec<usize>)| {
            let mut out: Vec<usize> =
                members.iter().flat_map(|&i| list[start[i]..start[i + 1]].to_vec()).collect();
            out.sort_unstable();
            out.dedup();
            out
        };
        let (bonds, angles) = (gather(&self.bonds), gather(&self.angles));
        let (mut was, mut now) = (vec![], vec![]);
        let energy = self.state(&bonds, &angles, &mut was);
        members.iter().zip(new).for_each(|(&i, &x)| self.place(i, x));
        let mut rise = self.state(&bonds, &angles, &mut now) - energy;
        let back = |walk: &mut Self| {
            members.iter().zip(&old).for_each(|(&i, &x)| walk.place(i, x));
        };
        if now.iter().zip(&was).any(|(&now, &was)| now > 0.0 && now > was) {
            back(self);
            return -1;
        }
        // single precision is enough for changes, and takes half the time
        let split = self.data.columns.len() / self.change.len().max(1);
        self.ahead.fill(0.0);
        add_rows(self.data.columns, &self.change, &mut self.ahead[..split]);
        if !self.f.is_empty() {
            self.f.copy_from_slice(self.data.f);
            for (k, &i) in members.iter().enumerate() {
                let kind = self.atoms.kind[i] as usize;
                self.scatter(kind, old[k], -1.0);
                self.scatter(kind, new[k], 1.0);
            }
            let both = self.f.chunks_exact(2).zip(self.data.f.chunks_exact(2));
            for (o, (a, b)) in self.rise.iter_mut().zip(both) {
                *o = (a[0] * a[0] + a[1] * a[1] - b[0] * b[0] - b[1] * b[1]) as f32;
            }
            add_rows(self.data.rows, &self.rise, &mut self.ahead[split..]);
        }
        for ((to, m), by) in self.m.iter_mut().zip(&*self.fit.m).zip(&self.ahead) {
            *to = m + *by as f64;
        }
        let cost = self.cost_of(&self.m);
        rise += (cost - self.cost) / 2.0;
        if rise > 0.0 && chance >= (-rise).exp() {
            back(self);
            return 0;
        }
        self.cost = cost;
        self.fit.m.copy_from_slice(&self.m);
        self.data.f.copy_from_slice(&self.f);
        self.data.h.iter_mut().zip(&self.change).for_each(|(h, c)| *h += *c as f64);
        for (&i, x) in members.iter().zip(new) {
            self.atoms.x[3 * i..3 * i + 3].copy_from_slice(x);
        }
        1
    }
}

/// Tries a move for each row of `u`: (accepted, against the limits).
pub fn walk<'a>(
    atoms: Atoms<'a>, data: Data<'a>, fit: Fit<'a>, ties: Ties<'a>, movers: &Movers, u: &[f64],
) -> (usize, usize) {
    let n = atoms.kind.len();
    let direct: Matrix = std::array::from_fn(|i| std::array::from_fn(|k| atoms.direct[3 * i + k]));
    let into = inverse(&direct);
    let mut all = Walk {
        direct,
        at: std::array::from_fn(|k| atoms.x.iter().skip(k).step_by(3).copied().collect()),
        inside: vec![false; n],
        before: vec![0.0; n],
        after: vec![0.0; n],
        change: vec![0.0; data.h.len()],
        ahead: vec![0.0; fit.m.len()],
        m: vec![0.0; fit.m.len()],
        f: vec![0.0; data.f.len()],
        rise: vec![0.0; data.f.len() / 2],
        bonds: found_in(ties.pairs, 2, n),
        angles: found_in(ties.triples, 3, n),
        powers: Powers::new(data.waves),
        cost: 0.0,
        atoms,
        data,
        fit,
        ties,
    };
    all.cost = all.cost_of(all.fit.m);
    let (mut accepted, mut refused) = (0, 0);
    let pick = |u: f64, n: usize| ((u * n as f64) as usize).min(n - 1);
    let (mut members, mut new) = (vec![], vec![]);
    for u in u.chunks_exact(7) {
        members.clear();
        new.clear();
        if u[0] < movers.share {
            let (a, b) = movers.swap;
            members.extend([a[pick(u[1], a.len())] as usize, b[pick(u[3], b.len())] as usize]);
            new.extend([all.position(members[1]), all.position(members[0])]);
        } else {
            let k = pick(u[1], movers.shift.len());
            let (a, b) = (movers.start[k] as usize, movers.start[k + 1] as usize);
            members.extend(movers.members[a..b].iter().map(|&i| i as usize));
            let (shift, turn) = (movers.shift[k], movers.turn[k]);
            if shift > 0.0 && (turn <= 0.0 || u[2] < 0.5) {
                let by = by(in_ball(&u[3..6], shift), &into);
                new.extend(members.iter().map(|&i| {
                    let x = all.position(i);
                    [x[0] + by[0], x[1] + by[1], x[2] + by[2]]
                }));
            } else {
                let w = in_ball(&u[3..6], turn);
                let mut centre = [0.0; 3];
                for &i in &members {
                    let x = all.position(i);
                    (0..3).for_each(|k| centre[k] += x[k] / members.len() as f64);
                }
                new.extend(members.iter().map(|&i| {
                    let x = all.position(i);
                    let v = by(std::array::from_fn(|k| x[k] - centre[k]), &direct);
                    let v = by(turned(v, w), &into);
                    [centre[0] + v[0], centre[1] + v[1], centre[2] + v[2]]
                }));
            }
        }
        match all.attempt(&members, &new, u[6]) {
            1 => {
                accepted += 1;
                if (all.fit.since + accepted) % all.fit.refit == 0 {
                    all.fit_scales();
                }
            }
            -1 => refused += 1,
            _ => {}
        }
    }
    (accepted, refused)
}
