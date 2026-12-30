//! The functions for aperiodic/images.py and integrate.py: see pixels.rs, orbit.rs and spots.rs.

use crate::check;
use crate::lattice;
use crate::orbit;
use crate::pixels::{self, Stack};
use crate::spots;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

type Array1<'py, T> = PyReadonlyArray1<'py, T>;
type Array2<'py, T> = PyReadonlyArray2<'py, T>;
type Array3<'py, T> = PyReadonlyArray3<'py, T>;
type New1<'py, T> = Bound<'py, PyArray1<T>>;
type New2<'py, T> = Bound<'py, PyArray2<T>>;
type New3<'py, T> = Bound<'py, PyArray3<T>>;

/// Truth values as numbers, 0 or 1.
fn numbers(v: &[bool]) -> &[u8] {
    // SAFETY: a bool is one byte, 0 or 1
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

fn stack<'a>(images: &'a Array3<f32>) -> PyResult<Stack<'a>> {
    let [deep, high, wide] = images.shape().try_into().unwrap();
    check(deep * high * wide > 0, "images")?;
    Ok(Stack { images: images.as_slice()?, deep, high, wide })
}

fn on_mesh(stack: &Stack, mesh: &Array3<f32>) -> PyResult<()> {
    let (rows, columns) = stack.mesh();
    check(mesh.shape() == [stack.deep, rows, columns], "the mesh")
}

fn inside(at: &[i64], size: usize) -> PyResult<()> {
    check(at.iter().all(|&k| k >= 0 && (k as usize) < size), "pixels")
}

/// n numbers from the bytes of a CBF image; None if there are too few.
#[pyfunction]
fn byte_offset<'py>(py: Python<'py>, data: &[u8], n: usize) -> Option<New1<'py, f32>> {
    let mut out = vec![0f32; n];
    pixels::byte_offset(data, &mut out).then(|| out.into_pyarray(py))
}

/// The lines of a CrysAlis image that start at `at`.
#[pyfunction]
fn crysalis<'py>(py: Python<'py>, data: &[u8], at: Array1<i64>, wide: usize, blocks: bool)
                 -> PyResult<New2<'py, f32>> {
    let at = at.as_slice()?;
    check(wide > 0 && at.iter().all(|&k| k >= 0), "lines")?;
    let mut out = vec![0f32; wide * at.len()];
    for (line, &k) in out.chunks_exact_mut(wide).zip(at) {
        pixels::crysalis(data, k as usize, blocks, line);
    }
    out.into_pyarray(py).reshape([at.len(), wide])
}

/// The background and the number of its pixels, on a mesh. `reach`: squares on either side, and
/// where few pixels are left.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ground<'py>(py: Python<'py>, images: Array3<f32>, free: Array3<bool>, reach: usize, far: usize,
               deep: usize, gain: f64, noise: f64) -> PyResult<(New3<'py, f32>, New3<'py, f32>)> {
    let stack = stack(&images)?;
    check(free.shape() == images.shape(), "sizes")?;
    let (rows, columns) = stack.mesh();
    let how = pixels::Ground { reach, far, deep, gain: gain as f32, noise: noise as f32 };
    let (base, n) = pixels::ground(&stack, numbers(free.as_slice()?), &how);
    let shape = [stack.deep, rows, columns];
    Ok((base.into_pyarray(py).reshape(shape)?, n.into_pyarray(py).reshape(shape)?))
}

/// The positions in the stack of the pixels above what the mesh says.
#[pyfunction]
fn above<'py>(py: Python<'py>, images: Array3<f32>, mesh: Array3<f32>)
              -> PyResult<New1<'py, i64>> {
    let stack = stack(&images)?;
    on_mesh(&stack, &mesh)?;
    Ok(pixels::above(&stack, mesh.as_slice()?).into_pyarray(py))
}

/// The mesh for images of a shape, between its middles, at positions in the stack.
#[pyfunction]
fn read_mesh<'py>(py: Python<'py>, mesh: Array3<f32>, at: Array1<i64>, shape: [usize; 3])
                  -> PyResult<New1<'py, f32>> {
    let stack = Stack { images: &[], deep: shape[0], high: shape[1], wide: shape[2] };
    on_mesh(&stack, &mesh)?;
    let at = at.as_slice()?;
    inside(at, shape.iter().product())?;
    let mesh = pixels::Between::new(mesh.as_slice()?, &stack);
    Ok(at.iter().map(|&k| mesh.at(k as usize)).collect::<Vec<_>>().into_pyarray(py))
}

/// (i, j, z) of each reciprocal vector x at the crossing closest to the image `near`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn predict<'py>(
    py: Python<'py>, axis: [f64; 3], inner: [f64; 9], outer: [f64; 9], beam: [f64; 3],
    start: f64, step: f64, detector: [f64; 9], origin: [f64; 3], size: [f64; 2],
    warp: Option<[f64; 14]>, x: Array2<f64>, near: Array1<f64>,
) -> PyResult<New2<'py, f64>> {
    check(x.shape() == [near.len(), 3], "sizes")?;
    let scan = orbit::Scan { axis, inner, outer, beam, start, step, detector, origin, size, warp };
    let out: Vec<f64> = x.as_slice()?.chunks_exact(3).zip(near.as_slice()?)
        .flat_map(|(x, &near)| scan.predict([x[0], x[1], x[2]], near)).collect();
    out.into_pyarray(py).reshape([near.len(), 3])
}

/// The normal equations of a drift for the spots `rows`, matrix and vector, and what is left over
/// for the numbers c now: see orbit.rs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn moves<'py>(
    py: Python<'py>, m: usize, at: Vec<usize>, part: Array1<f64>, slopes: Array3<f64>,
    off: Array2<f64>, rows: Vec<usize>, c: Array1<f64>, only_cost: bool,
) -> PyResult<(f64, Option<(New2<'py, f64>, New1<'py, f64>)>)> {
    let n = at.len();
    check(m > 1 && at.iter().all(|&k| k + 1 < m) && part.len() == n, "nodes")?;
    check(slopes.shape() == [n, 3, 5] && off.shape() == [n, 3] && c.len() == 5 * m, "sizes")?;
    check(rows.iter().all(|&k| k < n), "rows")?;
    let moves = orbit::Moves {
        m, at: &at, part: part.as_slice()?, slopes: slopes.as_slice()?, off: off.as_slice()?,
    };
    let c = c.as_slice()?;
    let cost = moves.cost(&rows, c);
    if only_cost {
        return Ok((cost, None));
    }
    let (mut matrix, mut vector) = (vec![0.0; 25 * m * m], vec![0.0; 5 * m]);
    moves.equations(&rows, c, &mut matrix, &mut vector);
    let matrix = matrix.into_pyarray(py).reshape([5 * m, 5 * m])?;
    Ok((cost, Some((matrix, vector.into_pyarray(py)))))
}

/// `Shape` of integrate.py: half, step, tables, size, angle, come.
type ShapeParts<'py> =
    (usize, f64, Array3<'py, f64>, [f64; 2], Array1<'py, f64>, Array1<'py, f64>);

fn shape<'a>(parts: &'a ShapeParts) -> PyResult<spots::Shape<'a>> {
    let (half, step, tables, size, angle, come) = parts;
    let n = tables.shape()[1];
    check(tables.shape() == [9, n, n] && n > 1 && *step > 0.0, "tables")?;
    check(angle.len() == come.len() && angle.len() > 1, "the curve")?;
    let (tables, angle, come) = (tables.as_slice()?, angle.as_slice()?, come.as_slice()?);
    Ok(spots::Shape { half: *half, step: *step, tables, n, size: *size, angle, come })
}

/// The reflections: weights of the wavelengths, i, j, z and turn for each of them, the first image
/// of each, how many it is summed over and how many are looked at.
type SpotParts<'py> = (
    Array1<'py, f64>, Array2<'py, f64>, Array2<'py, f64>, Array2<'py, f64>, Array2<'py, f64>,
    Array1<'py, i64>, Array1<'py, i64>, Array1<'py, i64>,
);

fn some<'a>(parts: &'a SpotParts) -> PyResult<spots::Spots<'a>> {
    let (weights, i, j, z, turn, first, count, look) = parts;
    let (n, waves) = (first.len(), weights.len());
    check([i, j, z, turn].iter().all(|v| v.shape() == [n, waves]) && waves > 0, "spots")?;
    check(count.len() == n && look.len() == n, "spots")?;
    let look = look.as_slice()?;
    check(look.iter().all(|k| (0..100_000).contains(k)), "spots")?;
    let (i, j) = (i.as_slice()?, j.as_slice()?);
    check(i.iter().chain(j).all(|v| v.abs() < 1e9), "positions")?;
    Ok(spots::Spots {
        waves,
        weights: weights.as_slice()?,
        i,
        j,
        z: z.as_slice()?,
        turn: turn.as_slice()?,
        first: first.as_slice()?,
        count: count.as_slice()?,
        look,
    })
}

/// What one unit of each spot puts into the pixels of the images `first` ... `last` - 1: values,
/// rows and starts of a sparse matrix by columns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn profiles<'py>(
    py: Python<'py>, spots: SpotParts, shape_: ShapeParts, first: i64, last: i64, size: [i64; 2],
    cut: f64, radius: f64,
) -> PyResult<(New1<'py, f32>, New1<'py, i32>, New1<'py, i32>)> {
    check((last - first) * size[0] * size[1] < i32::MAX as i64, "too many pixels")?;
    let out = spots::model(&some(&spots)?, &shape(&shape_)?, first, last, size[0], size[1],
                           cut as f32, radius);
    Ok((out.values.into_pyarray(py), out.rows.into_pyarray(py), out.start.into_pyarray(py)))
}

/// The rows of a sparse matrix, given by its columns, that have a number of their own in `to`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn choose<'py>(py: Python<'py>, values: Array1<f32>, rows: Array1<i32>, start: Array1<i32>,
               to: Array1<i32>) -> PyResult<(New1<'py, f32>, New1<'py, i32>, New1<'py, i32>)> {
    let (rows, start) = (rows.as_slice()?, start.as_slice()?);
    columns(start, rows, values.len(), to.len())?;
    let out = spots::choose(values.as_slice()?, rows, start, to.as_slice()?);
    Ok((out.0.into_pyarray(py), out.1.into_pyarray(py), out.2.into_pyarray(py)))
}

/// Whether a sparse matrix given by its columns is one.
fn columns(start: &[i32], rows: &[i32], values: usize, count: usize) -> PyResult<()> {
    check(start.first() == Some(&0) && start.is_sorted(), "columns")?;
    let size = start[start.len() - 1] as usize;
    check(size == rows.len() && size == values, "columns")?;
    check(rows.iter().all(|&r| r >= 0 && (r as usize) < count), "rows")
}

/// Sums over the pixels of each spot, see `Pixels::sums`.
#[pyfunction]
fn pixel_sums<'py>(py: Python<'py>, values: Array1<f64>, rows: Array1<i32>, start: Array1<i32>,
                   each: Array2<f64>, intensity: Array1<f64>) -> PyResult<New2<'py, f64>> {
    let [kinds, count] = each.shape().try_into().unwrap();
    check(kinds == 6 && start.len() == intensity.len() + 1, "sizes")?;
    let (rows, start, each) = (rows.as_slice()?, start.as_slice()?, each.as_slice()?);
    columns(start, rows, values.len(), count)?;
    let some = spots::Pixels {
        values: values.as_slice()?, rows, start, intensity: intensity.as_slice()?,
        each: std::array::from_fn(|k| &each[k * count..(k + 1) * count]),
    };
    some.sums().into_pyarray(py).reshape([intensity.len(), spots::SUMS])
}

/// Spots that overlap: from a sparse matrix, pixels by spots, given by its columns.
#[pyclass]
struct Overlaps(spots::Overlaps, usize);

#[pymethods]
impl Overlaps {
    #[new]
    fn new(values: Array1<f64>, rows: Array1<i32>, start: Array1<i32>, count: usize)
           -> PyResult<Self> {
        let (values, rows, start) = (values.as_slice()?, rows.as_slice()?, start.as_slice()?);
        columns(start, rows, values.len(), count)?;
        Ok(Overlaps(spots::Overlaps::new(values, rows, start, count), count))
    }

    /// Intensities for the counts d with the weights w, the diagonal of the normal matrix and, if
    /// wanted, that of its inverse; None if there is none.
    fn solve<'py>(&self, py: Python<'py>, d: Array1<f64>, w: Array1<f64>, inverse: bool)
                  -> PyResult<Option<[New1<'py, f64>; 3]>> {
        check(d.len() == self.1 && w.len() == self.1, "sizes")?;
        let out = self.0.solve(d.as_slice()?, w.as_slice()?, inverse);
        Ok(out.map(|v| v.map(|v| v.into_pyarray(py))))
    }
}

fn points<'a>(x: &'a Array2<f64>) -> PyResult<&'a [[f64; 3]]> {
    check(x.shape()[1] == 3, "points")?;
    Ok(x.as_slice()?.as_chunks().0)
}

/// Whole numbers next to h less one of the shifts, which one, and whether it is that close.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn index<'py>(py: Python<'py>, h: Array2<f64>, shifts: Array2<f64>, margin: Array1<f64>,
              within: f64) -> PyResult<(New2<'py, i64>, New1<'py, i64>, New1<'py, bool>)> {
    let (h, shifts) = (points(&h)?, points(&shifts)?);
    check(margin.len() == shifts.len(), "sizes")?;
    let (whole, which, close) = lattice::index(h, shifts, margin.as_slice()?, within);
    let whole = whole.into_flattened().into_pyarray(py).reshape([h.len(), 3])?;
    Ok((whole, which.into_pyarray(py), close.into_pyarray(py)))
}

/// Which points lie on a whole one after one of the shifts or its opposite.
#[pyfunction]
fn touched<'py>(py: Python<'py>, f: Array2<f64>, shifts: Array2<f64>, within: f64)
                -> PyResult<New1<'py, bool>> {
    Ok(lattice::touched(points(&f)?, points(&shifts)?, within).into_pyarray(py))
}

/// The vectors t after `climb`, and the shares of the weight on whole numbers, not a number where
/// the peaks do not fix the vector.
#[pyfunction]
fn climb<'py>(py: Python<'py>, t: Array2<f64>, x: Array2<f64>, w: Array1<f64>, within: f64)
              -> PyResult<(New2<'py, f64>, New1<'py, f64>)> {
    let (mut t, x) = (points(&t)?.to_vec(), points(&x)?);
    check(w.len() == x.len(), "sizes")?;
    let w = w.as_slice()?;
    let share: Vec<f64> =
        t.iter_mut().map(|t| lattice::climb(t, x, w, within).unwrap_or(f64::NAN)).collect();
    let shape = [t.len(), 3];
    Ok((t.into_flattened().into_pyarray(py).reshape(shape)?, share.into_pyarray(py)))
}

/// What the spots `good` with the intensities `i` say about the shape: rows, columns (not smaller)
/// and values of nine matrices, their vectors, and matrix and vector for the rocking curve.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn shape_sums<'py>(
    py: Python<'py>, spots: SpotParts, shape_: ShapeParts, i: Array1<f64>, good: Array1<i64>,
    images: Array3<f32>, valid: Array3<bool>, mesh: Array3<f32>, model: Array1<f64>, first: i64,
    gain: f64, noise: f64,
) -> PyResult<(New1<'py, i64>, New1<'py, i64>, New2<'py, f64>, New2<'py, f64>, New2<'py, f64>,
               New1<'py, f64>)> {
    let (spots, shape, stack) = (some(&spots)?, shape(&shape_)?, stack(&images)?);
    on_mesh(&stack, &mesh)?;
    check(valid.shape() == images.shape() && model.len() == images.len(), "sizes")?;
    let good = good.as_slice()?;
    check(i.len() == spots.first.len(), "intensities")?;
    inside(good, i.len())?;
    let seen = spots::Measured {
        stack,
        first,
        valid: numbers(valid.as_slice()?),
        mesh: mesh.as_slice()?,
        model: model.as_slice()?,
        gain,
        noise,
    };
    let out = spots::shape_sums(&spots, &shape, i.as_slice()?, good, &seen);
    let steps = out.come.len();
    let rows: Vec<i64> = out.matrix.iter().map(|v| v.0 as i64).collect();
    let columns: Vec<i64> = out.matrix.iter().map(|v| v.1 as i64).collect();
    let values: Vec<f64> = out.matrix.iter().flat_map(|v| v.2).collect();
    Ok((
        rows.into_pyarray(py),
        columns.into_pyarray(py),
        values.into_pyarray(py).reshape([out.matrix.len(), 9])?,
        out.vector.into_pyarray(py).reshape([9, shape.n * shape.n])?,
        out.steps.into_pyarray(py).reshape([steps, steps])?,
        out.come.into_pyarray(py),
    ))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(byte_offset, m)?)?;
    m.add_function(wrap_pyfunction!(crysalis, m)?)?;
    m.add_function(wrap_pyfunction!(ground, m)?)?;
    m.add_function(wrap_pyfunction!(above, m)?)?;
    m.add_function(wrap_pyfunction!(read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(predict, m)?)?;
    m.add_function(wrap_pyfunction!(moves, m)?)?;
    m.add_function(wrap_pyfunction!(profiles, m)?)?;
    m.add_function(wrap_pyfunction!(shape_sums, m)?)?;
    m.add_function(wrap_pyfunction!(choose, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_sums, m)?)?;
    m.add_function(wrap_pyfunction!(index, m)?)?;
    m.add_function(wrap_pyfunction!(touched, m)?)?;
    m.add_function(wrap_pyfunction!(climb, m)?)?;
    m.add_class::<Overlaps>()
}
