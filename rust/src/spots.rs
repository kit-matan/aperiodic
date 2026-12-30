//! Spots on detector images: what each puts into the pixels, the intensities of spots that
//! overlap, and what the pixels say about the shape. The formulas are those of `_profiles`,
//! `_solve`, `_inverse_diagonal` and `_shape_block` in aperiodic/integrate.py.

use crate::pixels::{Between, Stack};

/// The mean spot, see `Shape` in integrate.py.
pub struct Shape<'a> {
    pub half: usize,
    pub step: f64,
    /// 9 x n x n
    pub tables: &'a [f64],
    pub n: usize,
    pub size: [f64; 2],
    pub angle: &'a [f64],
    pub come: &'a [f64],
}

/// The spots, those with a second index once for each wavelength.
pub struct Spots<'a> {
    pub waves: usize,
    pub weights: &'a [f64],
    pub i: &'a [f64],
    pub j: &'a [f64],
    pub z: &'a [f64],
    /// degrees of the crystal angle in an image
    pub turn: &'a [f64],
    /// the first image of each, how many it is summed over, and how many are looked at
    pub first: &'a [i64],
    pub count: &'a [i64],
    pub look: &'a [i64],
}

/// The corners of the mesh square round a pixel, and their weights; no weight outside the table.
#[derive(Clone, Copy, Default)]
struct Nodes {
    at: [usize; 4],
    weight: [f64; 4],
}

impl Shape<'_> {
    fn nodes(&self, di: f64, dj: f64) -> Nodes {
        let n = self.n;
        let middle = (n - 1) as f64 / 2.0;
        let (a, b) = (di / self.step + middle, dj / self.step + middle);
        let (a0, b0) = (a.floor(), b.floor());
        let last = (n - 1) as f64;
        if !(a0 >= 0.0 && b0 >= 0.0 && a0 < last && b0 < last) {
            return Nodes::default();
        }
        let (u, v) = (a - a0, b - b0);
        let at = b0 as usize * n + a0 as usize;
        Nodes {
            at: [at, at + 1, at + n, at + n + 1],
            weight: [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v],
        }
    }

    /// How much each of the nine tables counts at (i, j).
    fn places(&self, i: f64, j: f64) -> [f64; 9] {
        let part = |v: f64, size: f64, k: usize| {
            let t = (v / size * 3.0 - 0.5).clamp(0.0, 2.0);
            (1.0 - (t - k as f64).abs()).max(0.0)
        };
        std::array::from_fn(|q| part(j, self.size[1], q / 3) * part(i, self.size[0], q % 3))
    }

    fn table(&self, places: &[f64; 9], out: &mut [f64]) {
        out.fill(0.0);
        for (table, &p) in self.tables.chunks_exact(self.n * self.n).zip(places) {
            if p != 0.0 {
                out.iter_mut().zip(table).for_each(|(o, t)| *o += p * t);
            }
        }
    }

    /// The share of the intensity that has come at a crystal angle.
    fn come(&self, e: f64) -> f64 {
        let (x, y) = (self.angle, self.come);
        let k = x.partition_point(|&x| x <= e);
        if k == 0 {
            y[0]
        } else if k == x.len() {
            y[k - 1]
        } else {
            y[k - 1] + (y[k] - y[k - 1]) / (x[k] - x[k - 1]) * (e - x[k - 1])
        }
    }
}

impl Spots<'_> {
    fn centre(&self, v: &[f64], n: usize) -> f64 {
        v[n * self.waves..][..self.waves].iter().zip(self.weights).map(|(a, b)| a * b).sum()
    }
}

/// The square of pixels round a spot.
struct Square {
    left: i64,
    top: i64,
    side: usize,
    /// for each wavelength and pixel: the mesh points and the share of a spot there
    nodes: Vec<Nodes>,
    share: Vec<f64>,
    /// the smallest distance from the middle, squared, for each pixel
    away: Vec<f64>,
    places: [f64; 9],
    table: Vec<f64>,
}

impl Square {
    fn new(shape: &Shape) -> Square {
        Square {
            left: 0,
            top: 0,
            side: 2 * shape.half + 1,
            nodes: Vec::new(),
            share: Vec::new(),
            away: Vec::new(),
            places: [0.0; 9],
            table: vec![0.0; shape.n * shape.n],
        }
    }

    fn set(&mut self, spots: &Spots, shape: &Shape, n: usize) {
        let (ci, cj) = (spots.centre(spots.i, n), spots.centre(spots.j, n));
        self.left = ci.floor() as i64 - shape.half as i64;
        self.top = cj.floor() as i64 - shape.half as i64;
        self.places = shape.places(ci, cj);
        shape.table(&self.places, &mut self.table);
        self.nodes.clear();
        self.share.clear();
        self.away.clear();
        self.away.resize(self.side * self.side, f64::INFINITY);
        for w in 0..spots.waves {
            let (i, j) = (spots.i[n * spots.waves + w], spots.j[n * spots.waves + w]);
            for y in 0..self.side {
                let dj = (self.top + y as i64) as f64 + 0.5 - j;
                for x in 0..self.side {
                    let di = (self.left + x as i64) as f64 + 0.5 - i;
                    let nodes = shape.nodes(di, dj);
                    let share = (0..4).map(|k| self.table[nodes.at[k]] * nodes.weight[k]).sum();
                    self.nodes.push(nodes);
                    self.share.push(share);
                    let away = &mut self.away[y * self.side + x];
                    *away = away.min(di * di + dj * dj);
                }
            }
        }
    }
}

/// A sparse matrix by columns.
#[derive(Default)]
pub struct Columns {
    pub values: Vec<f32>,
    pub rows: Vec<i32>,
    pub start: Vec<i32>,
}

/// What one unit of each spot puts into the pixels of the images `first` ... `last` - 1.
pub fn model(spots: &Spots, shape: &Shape, first: i64, last: i64, wide: i64, high: i64, cut: f32,
             radius: f64) -> Columns {
    let mut out = Columns::default();
    out.start.push(0);
    let mut square = Square::new(shape);
    let size = square.side * square.side;
    let (mut come, mut values) = (Vec::new(), Vec::new());
    for n in 0..spots.first.len() {
        square.set(spots, shape, n);
        let look = spots.look[n] as usize;
        values.clear();
        values.resize(look * size, 0f64);
        for w in 0..spots.waves {
            let (z, turn) = (spots.z[n * spots.waves + w], spots.turn[n * spots.waves + w]);
            come.clear();
            come.extend((0..=look).map(|k| {
                shape.come(((spots.first[n] + k as i64) as f64 - z) * turn)
            }));
            let share = &square.share[w * size..][..size];
            for (k, to) in values.chunks_exact_mut(size).enumerate() {
                let f = spots.weights[w] * (come[k + 1] - come[k]);
                to.iter_mut().zip(share).for_each(|(o, g)| *o += f * g);
            }
        }
        let top = values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b as f32));
        for (k, values) in values.chunks_exact(size).enumerate() {
            let image = spots.first[n] + k as i64;
            if image < first || image >= last {
                continue;
            }
            for y in 0..square.side {
                let j = square.top + y as i64;
                if j < 0 || j >= high {
                    continue;
                }
                let row = ((image - first) * high + j) * wide;
                for x in 0..square.side {
                    let i = square.left + x as i64;
                    let mut v = values[y * square.side + x] as f32;
                    if v < cut * top {
                        let close = square.away[y * square.side + x] <= radius * radius
                            && (k as i64) < spots.count[n];
                        v = if close { 1e-6 * top } else { 0.0 };
                    }
                    if v > 0.0 && i >= 0 && i < wide {
                        out.values.push(v);
                        out.rows.push((row + i) as i32);
                    }
                }
            }
        }
        out.start.push(out.values.len() as i32);
    }
    out
}

// Overlapping spots -----------------------------------------------------------------------------
/// The spots that share pixels with each other, in groups, each in an order that keeps those that
/// overlap close together; and the triangular matrices they are solved with.
pub struct Overlaps {
    /// the matrix by rows, and the columns and values of each
    start: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
    /// the place of each spot in the order, and the groups there
    place: Vec<usize>,
    groups: Vec<std::ops::Range<usize>>,
    /// for each place the first one it is tied to, and where its line starts in the triangle
    from: Vec<usize>,
    line: Vec<usize>,
}

impl Overlaps {
    pub fn new(values: &[f64], rows: &[i32], starts: &[i32], count: usize) -> Overlaps {
        let n = starts.len() - 1;
        let mut start = vec![0usize; count + 1];
        for &r in rows {
            start[r as usize + 1] += 1;
        }
        for r in 0..count {
            start[r + 1] += start[r];
        }
        let (mut next, mut columns) = (start.clone(), vec![0u32; rows.len()]);
        let mut sorted = vec![0f64; rows.len()];
        for c in 0..n {
            for k in starts[c] as usize..starts[c + 1] as usize {
                let to = &mut next[rows[k] as usize];
                columns[*to] = c as u32;
                sorted[*to] = values[k];
                *to += 1;
            }
        }
        // who shares a pixel with whom
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut seen = vec![u32::MAX; n];
        for c in 0..n {
            seen[c] = c as u32;
            for &r in &rows[starts[c] as usize..starts[c + 1] as usize] {
                for &d in &columns[start[r as usize]..start[r as usize + 1]] {
                    if seen[d as usize] != c as u32 {
                        seen[d as usize] = c as u32;
                        near[c].push(d);
                    }
                }
            }
        }
        // Cuthill and McKee's order
        let mut place = vec![usize::MAX; n];
        let (mut order, mut groups): (Vec<usize>, _) = (Vec::with_capacity(n), Vec::new());
        for c in 0..n {
            if place[c] != usize::MAX {
                continue;
            }
            let begin = order.len();
            // start from the far end of the group
            let mut root = c;
            for last in [false, true] {
                place[root] = begin;
                order.push(root);
                let mut k = begin;
                while k < order.len() {
                    let mut new: Vec<usize> = near[order[k]].iter().map(|&d| d as usize)
                        .filter(|&d| place[d] == usize::MAX).collect();
                    new.sort_by_key(|&d| (near[d].len(), d));
                    for d in new {
                        place[d] = order.len();
                        order.push(d);
                    }
                    k += 1;
                }
                if !last {
                    root = order[order.len() - 1];
                    for &d in &order[begin..] {
                        place[d] = usize::MAX;
                    }
                    order.truncate(begin);
                }
            }
            groups.push(begin..order.len());
        }
        let (mut from, mut line) = (Vec::with_capacity(n), vec![0]);
        for (k, &c) in order.iter().enumerate() {
            let first = near[c].iter().map(|&d| place[d as usize]).fold(k, usize::min);
            from.push(first);
            line.push(line[k] + k - first + 1);
        }
        Overlaps { start, columns, values: sorted, place, groups, from, line }
    }

    /// The intensities for the counts `d` with the weights `w`, the diagonal of the normal matrix
    /// and, if wanted, that of its inverse. None if the matrix has none.
    pub fn solve(&self, d: &[f64], w: &[f64], inverse: bool) -> Option<[Vec<f64>; 3]> {
        let n = self.place.len();
        let mut lower = vec![0f64; self.line[n]];
        let mut b = vec![0f64; n];
        for r in 0..w.len() {
            let all = self.start[r]..self.start[r + 1];
            let (columns, values) = (&self.columns[all.clone()], &self.values[all]);
            for (k, (&c, &v)) in columns.iter().zip(values).enumerate() {
                let (p, v) = (self.place[c as usize], v * w[r]);
                b[p] += v * d[r];
                for (&e, &u) in columns[..=k].iter().zip(values) {
                    let q = self.place[e as usize];
                    let (p, q) = (p.max(q), p.min(q));
                    lower[self.line[p] + q - self.from[p]] += v * u;
                }
            }
        }
        // neighbours that cannot be told apart share what there is
        let mut diagonal = vec![0f64; n];
        for p in 0..n {
            let v = &mut lower[self.line[p + 1] - 1];
            *v += if *v <= 0.0 { 1.0 } else { 1e-3 * *v };
            diagonal[p] = *v;
        }
        let at = |p: usize, q: usize| self.line[p] + q - self.from[p];
        for p in 0..n {
            for q in self.from[p]..=p {
                let first = self.from[p].max(self.from[q]);
                let (a, b) = (&lower[at(p, first)..at(p, q)], &lower[at(q, first)..at(q, q)]);
                let v = lower[at(p, q)] - a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
                lower[at(p, q)] = if q < p {
                    v / lower[at(q, q)]
                } else if v > 0.0 {
                    v.sqrt()
                } else {
                    return None;
                };
            }
        }
        for p in 0..n {
            let line = &lower[self.line[p]..self.line[p + 1] - 1];
            let v = b[p] - line.iter().zip(&b[self.from[p]..]).map(|(a, b)| a * b).sum::<f64>();
            b[p] = v / lower[at(p, p)];
        }
        for p in (0..n).rev() {
            b[p] /= lower[at(p, p)];
            let v = b[p];
            for q in self.from[p]..p {
                b[q] -= lower[at(p, q)] * v;
            }
        }
        let mut variance = vec![0f64; if inverse { n } else { 0 }];
        if inverse {
            // Takahashi's way: only the elements that the triangle has
            let mut z = vec![0f64; lower.len()];
            for group in &self.groups {
                for j in group.clone().rev() {
                    let below: Vec<usize> = (j + 1..group.end).filter(|&k| self.from[k] <= j)
                        .collect();
                    let pivot = lower[at(j, j)];
                    for &i in &below {
                        let sum: f64 = below.iter()
                            .map(|&k| z[at(i.max(k), i.min(k))] * lower[at(k, j)]).sum();
                        z[at(i, j)] = -sum / pivot;
                    }
                    let sum: f64 = below.iter().map(|&k| z[at(k, j)] * lower[at(k, j)]).sum();
                    z[at(j, j)] = (1.0 / pivot - sum) / pivot;
                    variance[j] = z[at(j, j)];
                }
            }
        }
        let back = |v: &[f64]| self.place.iter().map(|&p| v[p]).collect::<Vec<_>>();
        Some([back(&b), back(&diagonal), if inverse { back(&variance) } else { Vec::new() }])
    }
}

// Shape -----------------------------------------------------------------------------------------
/// The upper half of nine sparse symmetric matrices whose elements lie on a few lines beside the
/// diagonal.
struct Diagonals {
    n: usize,
    /// the number of each line, by its distance from the diagonal
    line: Vec<u32>,
    values: Vec<Vec<[f64; 9]>>,
}

impl Diagonals {
    fn new(n: usize) -> Diagonals {
        Diagonals { n, line: vec![u32::MAX; n], values: Vec::new() }
    }

    fn at(&mut self, row: usize, column: usize) -> &mut [f64; 9] {
        let line = &mut self.line[column - row];
        if *line == u32::MAX {
            *line = self.values.len() as u32;
            self.values.push(vec![[0.0; 9]; self.n]);
        }
        &mut self.values[*line as usize][row]
    }

    /// row, column and values of all that is not zero
    fn list(&self) -> Vec<(u32, u32, [f64; 9])> {
        let mut out = Vec::new();
        for (away, &line) in self.line.iter().enumerate().filter(|v| *v.1 != u32::MAX) {
            for (row, v) in self.values[line as usize].iter().enumerate() {
                if v.iter().any(|&v| v != 0.0) {
                    out.push((row as u32, (row + away) as u32, *v));
                }
            }
        }
        out
    }
}

/// What the pixels of some images say about the shape.
pub struct Sums {
    /// row, column (not smaller) and the values for the nine tables
    pub matrix: Vec<(u32, u32, [f64; 9])>,
    /// 9 x n^2
    pub vector: Vec<f64>,
    /// for the share that comes in each step of the crystal angle
    pub steps: Vec<f64>,
    pub come: Vec<f64>,
}

/// The images `first` ... with their background, and what the spots known put there.
pub struct Measured<'a> {
    pub stack: Stack<'a>,
    pub first: i64,
    pub valid: &'a [u8],
    pub mesh: &'a [f32],
    pub model: &'a [f64],
    pub gain: f64,
    pub noise: f64,
}

/// The sums over the spots of the numbers `good`, with the intensities `i`.
pub fn shape_sums(spots: &Spots, shape: &Shape, i: &[f64], good: &[i64], seen: &Measured)
                  -> Sums {
    let (nodes, waves) = (shape.n * shape.n, spots.waves);
    let steps = shape.angle.len() - 1;
    let mut matrix = Diagonals::new(nodes);
    let mut out = Sums {
        matrix: Vec::new(),
        vector: vec![0.0; 9 * nodes],
        steps: vec![0.0; steps * steps],
        come: vec![0.0; steps],
    };
    let rise: Vec<f64> = shape.come.windows(2).map(|v| v[1] - v[0]).collect();
    let mut square = Square::new(shape);
    let (side, size) = (square.side, square.side * square.side);
    let (high, wide) = (seen.stack.high as i64, seen.stack.wide as i64);
    let background = Between::new(seen.mesh, &seen.stack);
    for &n in good {
        let n = n as usize;
        square.set(spots, shape, n);
        let look = spots.look[n] as usize;
        // for each pixel: sums over the images of the weights by pairs of wavelengths, and of the
        // residuals
        let mut pairs = vec![0f64; size * waves * waves];
        let mut rest = vec![0f64; size * waves];
        for k in 0..look {
            let image = spots.first[n] + k as i64 - seen.first;
            if image < 0 || image >= seen.stack.deep as i64 {
                continue;
            }
            // the share of each step of the angle in this image, and of all
            let mut part = vec![0f64; waves * steps];
            let mut f = vec![0f64; waves];
            let mut now = vec![0f64; waves];
            for w in 0..waves {
                let (z, turn) = (spots.z[n * waves + w], spots.turn[n * waves + w]);
                let e = |k: usize| ((spots.first[n] + k as i64) as f64 - z) * turn;
                let (a, b) = (e(k), e(k + 1));
                f[w] = shape.come(b) - shape.come(a);
                for (s, angle) in shape.angle.windows(2).enumerate() {
                    let upto = |e: f64| ((e - angle[0]) / (angle[1] - angle[0])).clamp(0.0, 1.0);
                    part[w * steps + s] = upto(b) - upto(a);
                    now[w] += part[w * steps + s] * rise[s];
                }
            }
            let mut both = vec![0f64; waves * waves];
            let mut left = vec![0f64; waves];
            for y in 0..side {
                let j = square.top + y as i64;
                if j < 0 || j >= high {
                    continue;
                }
                for x in 0..side {
                    let column = square.left + x as i64;
                    if column < 0 || column >= wide {
                        continue;
                    }
                    let at = ((image * high + j) * wide + column) as usize;
                    if seen.valid[at] == 0 {
                        continue;
                    }
                    let (b, e) = (background.at(at) as f64, seen.model[at]);
                    let d = seen.stack.images[at] as f64 - b - e;
                    let weight = 1.0 / (seen.noise * seen.noise
                        + seen.gain * (b + e).max(0.02 * seen.gain) + (0.02 * e) * (0.02 * e));
                    let pixel = y * side + x;
                    let h = |w: usize| {
                        i[n] * spots.weights[w] * square.share[w * size + pixel]
                    };
                    let (mut full, mut seen_now) = (d, d);
                    for w in 0..waves {
                        full += h(w) * f[w];
                        seen_now += h(w) * now[w];
                    }
                    for v in 0..waves {
                        let a = i[n] * f[v] * spots.weights[v];
                        rest[pixel * waves + v] += weight * a * full;
                        left[v] += weight * h(v) * seen_now;
                        for w in 0..waves {
                            pairs[(pixel * waves + v) * waves + w] +=
                                weight * a * i[n] * f[w] * spots.weights[w];
                            both[v * waves + w] += weight * h(v) * h(w);
                        }
                    }
                }
            }
            for v in 0..waves {
                for (p, &a) in part[v * steps..][..steps].iter().enumerate() {
                    if a == 0.0 {
                        continue;
                    }
                    out.come[p] += a * left[v];
                    for w in 0..waves {
                        let by = a * both[v * waves + w];
                        out.steps[p * steps..][..steps].iter_mut()
                            .zip(&part[w * steps..][..steps]).for_each(|(o, b)| *o += by * b);
                    }
                }
            }
        }
        for pixel in 0..size {
            for v in 0..waves {
                let a = &square.nodes[v * size + pixel];
                for w in v..waves {
                    let by = pairs[(pixel * waves + v) * waves + w];
                    if by == 0.0 {
                        continue;
                    }
                    let b = &square.nodes[w * size + pixel];
                    for p in 0..4 {
                        for q in if v == w { p } else { 0 }..4 {
                            let mut value = by * a.weight[p] * b.weight[q];
                            if value == 0.0 {
                                continue;
                            }
                            let (r, c) = (a.at[p].min(b.at[q]), a.at[p].max(b.at[q]));
                            if r == c && v != w {
                                value *= 2.0;
                            }
                            let to = matrix.at(r, c);
                            to.iter_mut().zip(&square.places).for_each(|(o, s)| *o += value * s);
                        }
                    }
                }
                let by = rest[pixel * waves + v];
                if by != 0.0 {
                    for (t, &s) in square.places.iter().enumerate().filter(|v| *v.1 != 0.0) {
                        for p in 0..4 {
                            out.vector[t * nodes + a.at[p]] += by * a.weight[p] * s;
                        }
                    }
                }
            }
        }
    }
    out.matrix = matrix.list();
    out
}

/// The rows `to[row] >= 0` of a sparse matrix given by its columns, with these as new numbers.
pub fn choose(values: &[f32], rows: &[i32], start: &[i32], to: &[i32])
              -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let mut out = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()), vec![0]);
    for ends in start.windows(2) {
        let some = ends[0] as usize..ends[1] as usize;
        for (v, r) in values[some.clone()].iter().zip(&rows[some]) {
            let r = to[*r as usize];
            if r >= 0 {
                out.0.push(*v);
                out.1.push(r);
            }
        }
        out.2.push(out.1.len() as i32);
    }
    out
}

/// What the pixels of each spot add up to.
pub struct Pixels<'a> {
    /// the profiles, a sparse matrix, pixels by spots
    pub values: &'a [f64],
    pub rows: &'a [i32],
    pub start: &'a [i32],
    /// of each pixel: counts less the background, what the fit leaves, the background, the number
    /// of pixels it is from, the variance with and without the spots
    pub each: [&'a [f64]; 6],
    pub intensity: &'a [f64],
}

pub const SUMS: usize = 10;

impl Pixels<'_> {
    /// For each spot the sums of: its profile; what is found; background; its number of pixels;
    /// variances without and with spots, the latter by the share of the spot in the pixel; and of
    /// the counts and the profile less their means the squares and products, with the number of
    /// pixels last.
    pub fn sums(&self) -> Vec<f64> {
        let [counts, rest, level, n, plain, var] = self.each;
        let least = 1e-6 * self.intensity.iter().fold(1e-9f64, |a, b| a.max(b.abs()));
        let columns = || self.start.windows(2).map(|e| e[0] as usize..e[1] as usize);
        let mut whole = vec![0f64; counts.len()];
        for (some, &i) in columns().zip(self.intensity) {
            for k in some {
                whole[self.rows[k] as usize] += i.max(least) * self.values[k];
            }
        }
        let mut out = vec![0f64; SUMS * self.intensity.len()];
        for ((some, &i), out) in columns().zip(self.intensity).zip(out.chunks_exact_mut(SUMS)) {
            let size = some.len() as f64;
            let (mut a, mut mean) = ([0f64; 6], [0f64; 2]);
            for k in some.clone() {
                let (r, p) = (self.rows[k] as usize, self.values[k]);
                let part = i.max(least) * p / whole[r];
                a[0] += p;
                a[1] += rest[r] * part + i * p;
                a[2] += level[r];
                a[3] += n[r];
                a[4] += plain[r];
                a[5] += var[r] * part;
                mean[0] += counts[r];
                mean[1] += p;
            }
            let mean = mean.map(|m| m / size);
            let mut b = [0f64; 3];
            for k in some {
                let x = counts[self.rows[k] as usize] - mean[0];
                let y = self.values[k] - mean[1];
                b[0] += x * x;
                b[1] += x * y;
                b[2] += y * y;
            }
            out[..6].copy_from_slice(&a);
            out[6..9].copy_from_slice(&b);
            out[9] = size;
        }
        out
    }
}
