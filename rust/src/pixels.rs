//! Detector images: unpacking them, and the background round their spots. What the numbers mean
//! is in aperiodic/images.py and integrate.py. All of it runs on one processor, as integrate.py
//! gives each a part of the images.

use crate::dispatch;

// Files -----------------------------------------------------------------------------------------
/// The byte-offset compression of CBF files: false if the data end too early.
pub fn byte_offset(data: &[u8], out: &mut [f32]) -> bool {
    let (mut at, mut sum) = (0, 0i64);
    for v in out {
        let Some(&byte) = data.get(at) else { return false };
        at += 1;
        let mut step = byte as i8 as i64;
        if step == i8::MIN as i64 {
            let Some(two) = data.get(at..at + 2) else { return false };
            step = i16::from_le_bytes(two.try_into().unwrap()) as i64;
            at += 2;
            if step == i16::MIN as i64 {
                let Some(four) = data.get(at..at + 4) else { return false };
                step = i32::from_le_bytes(four.try_into().unwrap()) as i64;
                at += 4;
                if step == i32::MIN as i64 {
                    let Some(eight) = data.get(at..at + 8) else { return false };
                    step = i64::from_le_bytes(eight.try_into().unwrap());
                    at += 8;
                }
            }
        }
        sum = sum.wrapping_add(step);
        *v = sum as f32;
    }
    true
}

/// The compression of mar345 images (CCP4's PCK), see `_unpack` in area.py: false if the data end
/// too early.
pub fn pck(data: &[u8], cols: usize, out: &mut [f32]) -> bool {
    const BITS: [u32; 8] = [0, 4, 5, 6, 7, 8, 16, 32];
    let (mut at, mut held, mut have) = (0, 0u64, 0u32);
    let mut take = |k: u32| -> Option<i64> {
        while have < k {
            held |= (*data.get(at)? as u64) << have;
            at += 1;
            have += 8;
        }
        let v = held & ((1u64 << k) - 1);
        held >>= k;
        have -= k;
        Some(v as i64)
    };
    let mut all = vec![0i64; out.len()];
    let mut i = 0;
    while i < all.len() {
        let (Some(count), Some(size)) = (take(3), take(3)) else { return false };
        let size = BITS[size as usize];
        for _ in 0..1usize << count {
            if i == all.len() {
                break;
            }
            let Some(mut v) = take(size) else { return false };
            if size > 0 && v >> (size - 1) == 1 {
                v -= 1 << size;
            }
            if i > cols {
                v += (all[i - 1] + all[i - cols + 1] + all[i - cols] + all[i - cols - 1] + 2) / 4;
            } else if i > 0 {
                v += all[i - 1];
            }
            all[i] = v as i16 as i64; // the means are those of signed numbers of two bytes
            i += 1;
        }
    }
    for (o, v) in out.iter_mut().zip(all) {
        *o = v as u16 as f32;
    }
    true
}

/// `N` bytes at `at`, zeros behind the end.
fn bytes<const N: usize>(data: &[u8], at: usize) -> [u8; N] {
    let mut out = [0; N];
    if let Some(here) = data.get(at..) {
        let n = here.len().min(N);
        out[..n].copy_from_slice(&here[..n]);
    }
    out
}

/// A line of a CrysAlis image that starts at `at`, see `_lines` in images.py.
pub fn crysalis(data: &[u8], mut at: usize, blocks: bool, out: &mut [f32]) {
    fn escaped(data: &[u8], step: i32, at: &mut usize) -> i32 {
        match step {
            127 => {
                *at += 2;
                i16::from_le_bytes(bytes(data, *at - 2)) as i32
            }
            128.. => {
                *at += 4;
                i32::from_le_bytes(bytes(data, *at - 4))
            }
            _ => step,
        }
    }
    let mut sum = 0i32;
    let mut done = 0;
    let n = out.len();
    let packed = if blocks { n.saturating_sub(1) / 16 } else { 0 };
    while done < n {
        if done >= 1 && done < 1 + 16 * packed {
            let both = bytes::<1>(data, at)[0];
            at += 1;
            let mut steps = [0i32; 16];
            for (half, bits) in steps.chunks_exact_mut(8).zip([both & 15, both >> 4]) {
                let word = u64::from_le_bytes(bytes(data, at));
                at += bits as usize;
                let mask = (1u64 << bits) - 1;
                let zero = if bits > 1 { (mask >> 1) as i32 } else { 0 };
                for (k, step) in half.iter_mut().enumerate() {
                    *step = (word.checked_shr(bits as u32 * k as u32).unwrap_or(0) & mask) as i32
                        - zero;
                }
            }
            for step in steps {
                sum = sum.wrapping_add(escaped(data, step, &mut at));
                out[done] = sum as f32;
                done += 1;
            }
        } else {
            let step = bytes::<1>(data, at)[0] as i32 - 127;
            at += 1;
            sum = sum.wrapping_add(escaped(data, step, &mut at));
            out[done] = sum as f32;
            done += 1;
        }
    }
}

// Background ------------------------------------------------------------------------------------
/// The side of the squares, in pixels, for which a background is kept; CELL in integrate.py.
pub const CELL: usize = 4;

/// A stack of images, and the mesh of squares on each.
#[derive(Clone, Copy)]
pub struct Stack<'a> {
    pub images: &'a [f32],
    pub deep: usize,
    pub high: usize,
    pub wide: usize,
}

impl Stack<'_> {
    pub fn mesh(&self) -> (usize, usize) {
        (self.high.div_ceil(CELL), self.wide.div_ceil(CELL))
    }
}

/// What a square holds of the pixels that may be used.
#[derive(Clone, Default)]
struct Sums {
    count: Vec<f32>,
    total: Vec<f32>,
    most: Vec<f32>,
}

#[inline(always)]
fn squares<const F: bool>(images: &[f32], free: &[u8], wide: usize, sums: &mut Sums) {
    let columns = wide.div_ceil(CELL);
    let mut lines = vec![[0f32; CELL]; 3 * columns];
    let (count, rest) = lines.split_at_mut(columns);
    let (total, most) = rest.split_at_mut(columns);
    for (rows, used) in images.chunks(CELL * wide).zip(free.chunks(CELL * wide)) {
        count.fill([0.0; CELL]);
        total.fill([0.0; CELL]);
        most.fill([f32::NEG_INFINITY; CELL]);
        for (row, used) in rows.chunks_exact(wide).zip(used.chunks_exact(wide)) {
            let all = count.as_flattened_mut().iter_mut().zip(total.as_flattened_mut())
                .zip(most.as_flattened_mut()).zip(row.iter().zip(used));
            for (((n, t), m), (&v, &u)) in all {
                *n += u as f32;
                *t += if u != 0 { v } else { 0.0 };
                let v = if u != 0 { v } else { f32::NEG_INFINITY };
                *m = if v > *m { v } else { *m };
            }
        }
        sums.count.extend(count.iter().map(|v| v.iter().sum::<f32>()));
        sums.total.extend(total.iter().map(|v| v.iter().sum::<f32>()));
        sums.most.extend(most.iter().map(|v| v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))));
    }
}

fn all_squares(images: &[f32], free: &[u8], wide: usize, sums: &mut Sums) {
    dispatch!(squares(images: &[f32], free: &[u8], wide: usize, sums: &mut Sums));
}

/// Sums over the numbers up to `reach` on either side along an axis of a block (deep, rows,
/// columns), where `step` is how far neighbours lie apart and `n` how many there are.
#[inline(always)]
fn smear_lines<const F: bool>(v: &mut [f32], n: usize, step: usize, reach: usize) {
    let mut sum = vec![0f64; step];
    let mut old = vec![0f32; n * step];
    for block in v.chunks_exact_mut(n * step) {
        old.copy_from_slice(block);
        sum.fill(0.0);
        for line in old.chunks_exact(step).take(reach) {
            sum.iter_mut().zip(line).for_each(|(s, &v)| *s += v as f64);
        }
        for k in 0..n {
            if let Some(line) = old.get((k + reach) * step..(k + reach + 1) * step) {
                sum.iter_mut().zip(line).for_each(|(s, &v)| *s += v as f64);
            }
            if k > reach {
                let line = &old[(k - reach - 1) * step..][..step];
                sum.iter_mut().zip(line).for_each(|(s, &v)| *s -= v as f64);
            }
            block[k * step..][..step].iter_mut().zip(&sum).for_each(|(o, &s)| *o = s as f32);
        }
    }
}

fn smear(v: &mut [f32], n: usize, step: usize, reach: usize) {
    dispatch!(smear_lines(v: &mut [f32], n: usize, step: usize, reach: usize));
}

/// The same along the lines themselves, for two blocks at once.
fn smear_along(v: &mut [f32], w: &mut [f32], n: usize, reach: usize) {
    let mut old = vec![[0f32; 2]; n + 2 * reach + 1];
    for (v, w) in v.chunks_exact_mut(n).zip(w.chunks_exact_mut(n)) {
        for (o, (&v, &w)) in old[reach + 1..].iter_mut().zip(v.iter().zip(w.iter())) {
            *o = [v, w];
        }
        let mut sum = [0f64; 2];
        for o in &old[reach + 1..2 * reach + 1] {
            sum = [sum[0] + o[0] as f64, sum[1] + o[1] as f64];
        }
        for (k, (v, w)) in v.iter_mut().zip(w).enumerate() {
            let (new, gone) = (old[k + 2 * reach + 1], old[k]);
            sum[0] += new[0] as f64 - gone[0] as f64;
            sum[1] += new[1] as f64 - gone[1] as f64;
            (*v, *w) = (sum[0] as f32, sum[1] as f32);
        }
    }
}

/// The mean of the free pixels round each square, and their number.
fn level(count: &[f32], total: &[f32], stack: &Stack, reach: usize, deep: usize)
         -> (Vec<f32>, Vec<f32>) {
    let (rows, columns) = stack.mesh();
    let (mut n, mut mean) = (count.to_vec(), total.to_vec());
    smear_along(&mut n, &mut mean, columns, reach);
    for v in [&mut n, &mut mean] {
        smear(v, rows, columns, reach);
        if stack.deep > 1 && deep > 0 {
            smear(v, stack.deep, rows * columns, deep);
        }
    }
    mean.iter_mut().zip(&n).for_each(|(t, n)| *t /= n.max(0.5));
    (mean, n)
}

/// How wide the mean of a background is taken, and the noise of a pixel.
pub struct Ground {
    /// squares on either side, those where most pixels are covered, and images
    pub reach: usize,
    pub far: usize,
    pub deep: usize,
    pub gain: f32,
    pub noise: f32,
}

/// The background, and the number of pixels it is from: see `_ground` in integrate.py.
pub fn ground(stack: &Stack, free: &[u8], how: &Ground) -> (Vec<f32>, Vec<f32>) {
    let (rows, columns) = stack.mesh();
    let size = stack.high * stack.wide;
    let mut all = Sums::default();
    for (image, free) in stack.images.chunks_exact(size).zip(free.chunks_exact(size)) {
        all_squares(image, free, stack.wide, &mut all);
    }
    let (mut base, mut n) = level(&all.count, &all.total, stack, how.reach, how.deep);
    for _ in 0..2 {
        let (mut count, mut total) = (all.count.clone(), all.total.clone());
        for (k, &most) in all.most.iter().enumerate() {
            let limit = limit(base[k], 4.0, how) + how.gain;
            if most < limit {
                continue;
            }
            // a bright pixel somewhere in this square
            let (image, row, column) = (k / (rows * columns), k / columns % rows, k % columns);
            let (mut a, mut b) = ([0f32; CELL], [0f32; CELL]);
            for y in row * CELL..stack.high.min((row + 1) * CELL) {
                for x in column * CELL..stack.wide.min((column + 1) * CELL) {
                    let at = image * size + y * stack.wide + x;
                    if free[at] != 0 && stack.images[at] < limit {
                        a[x % CELL] += 1.0;
                        b[x % CELL] += stack.images[at];
                    }
                }
            }
            (count[k], total[k]) = (a.iter().sum(), b.iter().sum());
        }
        (base, n) = level(&count, &total, stack, how.reach, how.deep);
    }
    if n.iter().any(|&n| n < 40.0) {
        let (far, m) = level(&all.count, &all.total, stack, how.far, how.deep);
        for k in 0..n.len() {
            if n[k] < 40.0 {
                (base[k], n[k]) = (far[k], m[k]);
            }
        }
    }
    (base, n)
}

/// `times` the noise of a pixel above the background.
fn limit(base: f32, times: f32, how: &Ground) -> f32 {
    base + times * (how.noise * how.noise + how.gain * base.max(0.02 * how.gain)).sqrt()
}

#[inline(always)]
fn brighter<const F: bool>(rows: &[f32], limits: &[f32], first: usize, out: &mut Vec<i64>) {
    const SOME: usize = 32;
    let wide = limits.len();
    for (r, row) in rows.chunks_exact(wide).enumerate() {
        for (k, (part, limits)) in row.chunks(SOME).zip(limits.chunks(SOME)).enumerate() {
            let count: u32 = part.iter().zip(limits).map(|(v, l)| (v > l) as u32).sum();
            if count > 0 {
                let at = first + r * wide + k * SOME;
                let bright = part.iter().zip(limits).enumerate().filter(|(_, (v, l))| v > l);
                out.extend(bright.map(|(x, _)| (at + x) as i64));
            }
        }
    }
}

/// The pixels above the limits that a mesh gives, by their place in the stack.
pub fn above(stack: &Stack, mesh: &[f32]) -> Vec<i64> {
    fn some(rows: &[f32], limits: &[f32], first: usize, out: &mut Vec<i64>) {
        dispatch!(brighter(rows: &[f32], limits: &[f32], first: usize, out: &mut Vec<i64>));
    }
    let mut out = Vec::new();
    let mut limits = vec![0f32; stack.wide];
    let mut lines = mesh.chunks_exact(stack.mesh().1);
    for (k, image) in stack.images.chunks_exact(stack.high * stack.wide).enumerate() {
        for (y, rows) in image.chunks(CELL * stack.wide).enumerate() {
            for (to, &v) in limits.chunks_mut(CELL).zip(lines.next().unwrap()) {
                to.fill(v);
            }
            some(rows, &limits, (k * stack.high + y * CELL) * stack.wide, &mut out);
        }
    }
    out
}

/// Reads a mesh between its middles: see `_read` in integrate.py.
pub struct Between<'a> {
    mesh: &'a [f32],
    rows: usize,
    columns: usize,
    high: usize,
    wide: usize,
    /// for each row and column of pixels the middle before it, and the way to the next
    down: Vec<(usize, f64)>,
    across: Vec<(usize, f64)>,
}

impl<'a> Between<'a> {
    pub fn new(mesh: &'a [f32], stack: &Stack) -> Between<'a> {
        let (rows, columns) = stack.mesh();
        let place = |x: usize, n: usize| {
            let v = ((x as f64 + 0.5) / CELL as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let a = (v as usize).min(n.saturating_sub(2));
            (a, v - a as f64)
        };
        Between {
            mesh,
            rows,
            columns,
            high: stack.high,
            wide: stack.wide,
            down: (0..stack.high).map(|y| place(y, rows)).collect(),
            across: (0..stack.wide).map(|x| place(x, columns)).collect(),
        }
    }

    /// The value at a pixel, given by its place in the stack.
    pub fn at(&self, at: usize) -> f32 {
        let (r, x) = (at / self.wide, at % self.wide);
        let (image, y) = (r / self.high, r % self.high);
        let ((a, v), (b, u)) = (self.down[y], self.across[x]);
        let first = &self.mesh[(image * self.rows + a) * self.columns + b..];
        let line = |k: usize| {
            let next = if self.columns > 1 { u * first[k + 1] as f64 } else { 0.0 };
            (1.0 - u) * first[k] as f64 + next
        };
        let next = if self.rows > 1 { v * line(self.columns) } else { 0.0 };
        ((1.0 - v) * line(0) + next) as f32
    }
}
