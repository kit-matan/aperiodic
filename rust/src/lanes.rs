//! Eight numbers at a time, written so that the compiler makes vector instructions of them, and
//! exp, sin and cos for them. They agree with the C library to about 1 part in 10^15.
//!
//! `F` says whether the processor multiplies and adds in one step; see `dispatch!`.

use std::array::from_fn;

pub const LANES: usize = 8;

#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct V(pub [f64; LANES]);

pub const ZERO: V = V([0.0; LANES]);

impl V {
    #[inline(always)]
    pub fn all(x: f64) -> V {
        V([x; LANES])
    }
    /// The first eight of `x`; what is missing repeats the last one.
    #[inline(always)]
    pub fn load(x: &[f64]) -> V {
        match x.first_chunk::<LANES>() {
            Some(x) => V(*x),
            None => V(from_fn(|k| x[k.min(x.len() - 1)])),
        }
    }
    /// self * b + c
    #[inline(always)]
    pub fn mul_add<const F: bool>(self, b: V, c: V) -> V {
        if F {
            V(from_fn(|k| self.0[k].mul_add(b.0[k], c.0[k])))
        } else {
            V(from_fn(|k| self.0[k] * b.0[k] + c.0[k]))
        }
    }
    /// `self` where a < b, else `other`
    #[inline(always)]
    pub fn where_less(self, a: V, b: V, other: V) -> V {
        V(from_fn(|k| if a.0[k] < b.0[k] { self.0[k] } else { other.0[k] }))
    }
    #[inline(always)]
    pub fn min(self) -> f64 {
        self.0.iter().fold(f64::INFINITY, |a, &b| if b < a { b } else { a })
    }
}

macro_rules! operator {
    ($trait:ident, $name:ident, $op:tt) => {
        impl std::ops::$trait for V {
            type Output = V;
            #[inline(always)]
            fn $name(self, other: V) -> V {
                V(from_fn(|k| self.0[k] $op other.0[k]))
            }
        }
        impl std::ops::$trait<f64> for V {
            type Output = V;
            #[inline(always)]
            fn $name(self, other: f64) -> V {
                V(from_fn(|k| self.0[k] $op other))
            }
        }
    };
}
operator!(Add, add, +);
operator!(Sub, sub, -);
operator!(Mul, mul, *);
operator!(Div, div, /);

/// 1.5 * 2^52: adding it rounds to a whole number, which the lowest bits then hold.
const ROUND: f64 = 6755399441055744.0;

#[inline(always)]
fn polynomial<const F: bool, const N: usize>(x: V, c: [f64; N]) -> V {
    let mut out = V::all(c[0]);
    for &a in &c[1..] {
        out = out.mul_add::<F>(x, V::all(a));
    }
    out
}

/// exp(x); 0 below -708.
#[inline(always)]
pub fn exp<const F: bool>(x: V) -> V {
    const LN2_HIGH: f64 = 6.93147180369123816490e-01;
    const LN2_LOW: f64 = 1.90821492927058770002e-10;
    let clipped = x.where_less(V::all(-708.0), x, V::all(-708.0));
    let clipped = clipped.where_less(clipped, V::all(709.0), V::all(709.0));
    let shifted = clipped.mul_add::<F>(V::all(std::f64::consts::LOG2_E), V::all(ROUND));
    let n = shifted - ROUND;
    let r = n.mul_add::<F>(V::all(-LN2_HIGH), clipped);
    let r = n.mul_add::<F>(V::all(-LN2_LOW), r);
    let p = polynomial::<F, 14>(
        r,
        [
            1.0 / 6227020800.0,
            1.0 / 479001600.0,
            1.0 / 39916800.0,
            1.0 / 3628800.0,
            1.0 / 362880.0,
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ],
    );
    let power = V(from_fn(|k| {
        f64::from_bits((shifted.0[k].to_bits().wrapping_add(1023)) << 52)
    }));
    (p * power).where_less(V::all(-708.0), x, ZERO)
}

/// (cos, sin) of 2 pi t. The polynomials are those of fdlibm, for |angle| <= pi / 4.
#[inline(always)]
pub fn turn<const F: bool>(t: V) -> (V, V) {
    let shifted = t * 4.0 + ROUND;
    let quarter = shifted - ROUND;
    let r = quarter.mul_add::<F>(V::all(-0.25), t) * std::f64::consts::TAU;
    let z = r * r;
    let s = polynomial::<F, 6>(
        z,
        [
            1.58969099521155010221e-10,
            -2.50507602534068634195e-08,
            2.75573137070700676789e-06,
            -1.98412698298579493134e-04,
            8.33333333332248946124e-03,
            -1.66666666666666324348e-01,
        ],
    );
    let c = polynomial::<F, 6>(
        z,
        [
            -1.13596475577881948265e-11,
            2.08757232129817482790e-09,
            -2.75573143513906633035e-07,
            2.48015872894767294178e-05,
            -1.38888888888741095749e-03,
            4.16666666666666019037e-02,
        ],
    );
    let sine = (s * z).mul_add::<F>(r, r);
    let cosine = (c * z - 0.5).mul_add::<F>(z, V::all(1.0));
    let cos = V(from_fn(|k| {
        let q = shifted.0[k].to_bits();
        let odd = (q & 1).wrapping_neg();
        let value = (cosine.0[k].to_bits() & !odd) | (sine.0[k].to_bits() & odd);
        f64::from_bits(value ^ ((q.wrapping_add(1) >> 1 & 1) << 63))
    }));
    let sin = V(from_fn(|k| {
        let q = shifted.0[k].to_bits();
        let odd = (q & 1).wrapping_neg();
        let value = (sine.0[k].to_bits() & !odd) | (cosine.0[k].to_bits() & odd);
        f64::from_bits(value ^ ((q >> 1 & 1) << 63))
    }));
    (cos, sin)
}

/// Calls `$function::<true>` with the instructions of recent processors where there are any, else
/// `$function::<false>`. The function and all it calls must be `#[inline(always)]`.
#[macro_export]
macro_rules! dispatch {
    ($function:ident($($arg:ident: $type:ty),* $(,)?)) => {{
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fast($($arg: $type),*) {
            $function::<true>($($arg),*)
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the processor has just said that it has them
            return unsafe { fast($($arg),*) };
        }
        $function::<{ cfg!(target_arch = "aarch64") }>($($arg),*)
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 4e-16 * b.abs().max(1.0), "{a} {b}");
    }

    #[test]
    fn functions() {
        for i in -4000..4000 {
            let t = i as f64 * 0.01237;
            let (c, s) = turn::<false>(V::all(t));
            let r = (t - t.round()) * std::f64::consts::TAU;
            close(c.0[3], r.cos());
            close(s.0[5], r.sin());
            let x = i as f64 * 0.17;
            let (a, b) = (exp::<false>(V::all(x)).0[0], x.exp());
            assert!((a - b).abs() <= 4e-16 * b, "{x} {a} {b}");
        }
        assert_eq!(exp::<false>(V::all(-800.0)).0[0], 0.0);
        assert_eq!(turn::<true>(V::all(0.25)).0.0[0], 0.0);
    }
}
