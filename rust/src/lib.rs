//! The inner loops of Aperiodic, for Python. Where aperiodic/ calls them it has the same
//! calculation in NumPy as well, which is used where this module is not there and which
//! tests/test_kernels.py compares it with.

mod absorb;
mod atom;
mod bands;
mod crystal;
mod density;
mod lanes;
mod lattice;
mod measure;
mod normal;
mod orbit;
mod pixels;
mod profile;
mod rings;
mod rules;
mod shells;
mod spots;
mod stacks;
mod tof;
mod wander;

use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1, PyReadwriteArray2,
    PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn check(right: bool, what: &str) -> PyResult<()> {
    if right { Ok(()) } else { Err(PyValueError::new_err(format!("kernels: {what}"))) }
}

fn terms(numbers: &[i64], factors: &[f64], slots: usize, sources: usize)
         -> PyResult<Vec<atom::Term>> {
    check(numbers.len() == 3 * factors.len(), "terms")?;
    numbers
        .chunks_exact(3)
        .zip(factors)
        .map(|(t, &number)| {
            let t = [t[0] as usize, t[1] as usize, t[2] as usize];
            check(t[0] < slots && t[1] < sources && t[2] < atom::SCALES, "a term")?;
            Ok(atom::Term { slot: t[0], source: t[1], scale: t[2], number })
        })
        .collect()
}

type Array1<'py, T> = PyReadonlyArray1<'py, T>;
type Array2<'py, T> = PyReadonlyArray2<'py, T>;
type Complex = numpy::Complex64;

/// One complex number is two real ones.
fn parts(v: &mut [Complex]) -> *mut f64 {
    v.as_mut_ptr().cast()
}

/// The atoms of a structure and the reflections, for structure factors and intensities.
#[pyclass]
struct Crystal(crystal::Crystal);

#[pymethods]
impl Crystal {
    /// `squares` of sin(theta)/lambda, one for each reflection; `width` parameters
    #[new]
    fn new(squares: Array1<f64>, width: usize) -> PyResult<Self> {
        Ok(Crystal(crystal::Crystal {
            count: squares.len(),
            width,
            squares: squares.as_slice()?.to_vec(),
            lattices: Vec::new(),
            factors: Vec::new(),
            atoms: Vec::new(),
        }))
    }

    /// The indices, modulation vectors and operations of a part of the structure. Returns its
    /// number.
    #[allow(clippy::too_many_arguments)]
    fn lattice(
        &mut self, h: Array2<f64>, vectors: Array2<f64>, lengths: Array1<f64>,
        kind_nodes: Vec<usize>, rotations: Array2<f64>, moments: Array2<f64>, alike: Vec<usize>,
        shifts: Array2<f64>, opposite: Array1<bool>, times: Array1<f64>,
    ) -> PyResult<usize> {
        let [n, dimension] = h.shape().try_into().unwrap();
        let (kinds, ops) = (kind_nodes.len(), opposite.len());
        check((3..=16).contains(&dimension) && n == self.0.count, "indices")?;
        check(vectors.shape() == [dimension - 3, 3] && lengths.len() == 3, "cell")?;
        check(rotations.shape() == [kinds, dimension * dimension], "rotations")?;
        check(shifts.shape() == [ops, dimension] && times.len() == ops, "operations")?;
        check(alike.len() == kinds + 1 && alike.is_sorted() && alike[kinds] == ops, "kinds")?;
        check([[0, 9], [kinds, 9]].contains(&moments.shape().try_into().unwrap()), "moments")?;
        let (rotations, moments) = (rotations.as_slice()?, moments.as_slice()?);
        self.0.lattices.push(atom::Lattice {
            dimension,
            h: h.as_slice()?.to_vec(),
            vectors: vectors.as_slice()?.to_vec(),
            lengths: lengths.as_slice()?.to_vec(),
            kinds: (0..kinds)
                .map(|k| atom::Kind {
                    nodes: kind_nodes[k],
                    rotation: rotations[k * dimension * dimension..][..dimension * dimension]
                        .to_vec(),
                    moment: moments.get(9 * k..9 * k + 9).unwrap_or(&[]).to_vec(),
                    alike: alike[k]..alike[k + 1],
                })
                .collect(),
            shifts: shifts.as_slice()?.to_vec(),
            opposite: opposite.as_slice()?.to_vec(),
            times: times.as_slice()?.to_vec(),
        });
        Ok(self.0.lattices.len() - 1)
    }

    /// The form factors of a kind of atom. Returns their number.
    fn factor(&mut self, values: Array1<Complex>) -> PyResult<usize> {
        check(values.len() == self.0.count, "form factors")?;
        self.0.factors.push(values.as_slice()?.iter().flat_map(|v| [v.re, v.im]).collect());
        Ok(self.0.factors.len() - 1)
    }

    /// An atom, whose parameters start with number `first`.
    #[allow(clippy::too_many_arguments)]
    fn atom(
        &mut self, lattice: usize, factor: usize, share: f64, isotropic: bool, x: Array1<f64>,
        mean: Array1<f64>, moves: bool, main_only: bool,
        nodes: Vec<(Array2<f64>, Array2<f64>, Array2<f64>)>, term_numbers: Array2<i64>,
        term_factors: Array1<f64>, magnetic_numbers: Array2<i64>, magnetic_factors: Array1<f64>,
        slots: usize, first: usize, magnetic_factor: Option<Array1<f64>>,
    ) -> PyResult<()> {
        check(lattice < self.0.lattices.len() && factor < self.0.factors.len(), "numbers")?;
        let place = &self.0.lattices[lattice];
        check(place.kinds.iter().all(|k| k.nodes < nodes.len()) && !nodes.is_empty(), "nodes")?;
        check(x.len() == 3 && mean.len() == if isotropic { 1 } else { 6 }, "x and U")?;
        check(slots > 0 && first + slots - 1 <= self.0.width, "parameters")?;
        let sources = nodes[0].2.shape()[0];
        let mut all = Vec::new();
        for (turns, tensor, weights) in &nodes {
            let count = turns.shape()[1];
            check(
                count > 0
                    && turns.shape()[0] == place.dimension - 3 + 3 * moves as usize
                    && [[0, count], [6, count]].contains(&tensor.shape().try_into().unwrap())
                    && weights.shape() == [sources, count]
                    && !(isotropic && tensor.shape()[0] > 0),
                "nodes",
            )?;
            all.push(atom::Nodes {
                count,
                turns: turns.as_slice()?.to_vec(),
                tensor: tensor.as_slice()?.to_vec(),
                sources: weights.as_slice()?.to_vec(),
            });
        }
        let magnetic = match &magnetic_factor {
            None => None,
            Some(v) => {
                check(v.len() == self.0.count, "magnetic form factors")?;
                check(place.kinds.iter().all(|k| k.moment.len() == 9), "moments")?;
                let terms = terms(magnetic_numbers.as_slice()?, magnetic_factors.as_slice()?,
                                  3 * slots, sources)?;
                Some((terms, v.as_slice()?.to_vec()))
            }
        };
        self.0.atoms.push(atom::Atom {
            lattice,
            isotropic,
            x: x.as_slice()?.to_vec(),
            mean: mean.as_slice()?.to_vec(),
            moves,
            main_only,
            nodes: all,
            terms: terms(term_numbers.as_slice()?, term_factors.as_slice()?, slots, sources)?,
            magnetic,
            slots,
            first,
            factor,
            share,
        });
        Ok(())
    }

    /// Adds the structure factors, and their derivatives, to the arrays.
    #[pyo3(signature = (value, slopes, moment, moment_slopes))]
    fn factors<'py>(
        &self, py: Python<'py>, mut value: PyReadwriteArray1<'py, Complex>,
        mut slopes: Option<PyReadwriteArray2<'py, Complex>>,
        mut moment: Option<PyReadwriteArray2<'py, Complex>>,
        mut moment_slopes: Option<PyReadwriteArray3<'py, Complex>>,
    ) -> PyResult<()> {
        let (n, width) = (self.0.count, self.0.width);
        let magnetic = self.0.atoms.iter().any(|a| a.magnetic.is_some());
        check(value.len() == n, "the result")?;
        check(slopes.as_ref().is_none_or(|v| v.shape() == [n, width]), "slopes")?;
        check(
            !magnetic
                || moment.as_ref().is_some_and(|m| m.shape() == [n, 3])
                    && (slopes.is_none()
                        || moment_slopes.as_ref().is_some_and(|m| m.shape() == [n, 3, width])),
            "moments",
        )?;
        let null = std::ptr::null_mut();
        let used = vec![true; if slopes.is_some() { width } else { 0 }];
        let mut out = crystal::Factors {
            value: parts(value.as_slice_mut()?),
            slopes: slopes.as_mut().map_or(Ok(null), |v| v.as_slice_mut().map(parts))?,
            moment: null,
            moment_slopes: null,
        };
        if magnetic {
            out.moment = moment.as_mut().map_or(Ok(null), |v| v.as_slice_mut().map(parts))?;
            out.moment_slopes =
                moment_slopes.as_mut().map_or(Ok(null), |v| v.as_slice_mut().map(parts))?;
        }
        py.detach(|| crystal::run(&self.0, &used, crystal::Out::Factors(out)));
        Ok(())
    }

    /// Fills `value` with the intensities for an unpolarised beam, and `slopes` with their
    /// derivatives by the parameters times a sparse matrix given by its columns. `directions`:
    /// unit vectors along Q, for a magnetic structure. `besides`: a structure factor to add to that
    /// of the atoms, its real and imaginary part in two columns.
    #[pyo3(signature = (value, directions, columns, slopes, besides=None))]
    fn intensities<'py>(
        &self, py: Python<'py>, mut value: PyReadwriteArray1<'py, f64>,
        directions: Option<Array2<'py, f64>>,
        columns: Option<(Array1<'py, f64>, Array1<'py, i32>, Array1<'py, i32>)>,
        mut slopes: Option<PyReadwriteArray2<'py, f64>>, besides: Option<Array2<'py, f64>>,
    ) -> PyResult<()> {
        let (n, width) = (self.0.count, self.0.width);
        let magnetic = self.0.atoms.iter().any(|a| a.magnetic.is_some());
        check(besides.as_ref().is_none_or(|v| v.shape() == [n, 2]), "besides")?;
        check(value.len() == n, "the result")?;
        check(directions.is_some() || !magnetic, "directions")?;
        check(directions.as_ref().is_none_or(|v| v.shape() == [n, 3]), "directions")?;
        check(columns.is_some() == slopes.is_some(), "slopes")?;
        let mut used = Vec::new();
        let matrix = match &columns {
            None => None,
            Some((values, rows, start)) => {
                let (values, rows, start) =
                    (values.as_slice()?, rows.as_slice()?, start.as_slice()?);
                check(!start.is_empty() && start[0] == 0 && start.is_sorted(), "columns")?;
                let size = start[start.len() - 1] as usize;
                check(size == rows.len() && size == values.len(), "columns")?;
                check(rows.iter().all(|&p| (0..width as i32).contains(&p)), "columns")?;
                let shape = [n, start.len() - 1];
                check(slopes.as_ref().is_some_and(|v| v.shape() == shape), "slopes")?;
                used = vec![false; width];
                for &p in rows {
                    used[p as usize] = true;
                }
                Some(crystal::Columns { values, rows, start })
            }
        };
        let out = crystal::Intensities {
            value: value.as_slice_mut()?.as_mut_ptr(),
            slopes: slopes.as_mut().map_or(Ok(std::ptr::null_mut()), |v| {
                v.as_slice_mut().map(|v| v.as_mut_ptr())
            })?,
            columns: matrix.as_ref().filter(|_| width > 0),
            directions: match &directions {
                Some(v) if magnetic => v.as_slice()?,
                _ => &[],
            },
            besides: besides.as_ref().map_or(Ok(&[][..]), |v| v.as_slice())?,
        };
        py.detach(|| crystal::run(&self.0, &used, crystal::Out::Intensities(out)));
        Ok(())
    }
}

#[pyfunction]
/// N = D^T diag(w) D and g = D^T (w r)
fn normal_equations<'py>(
    py: Python<'py>, d: Array2<'py, f64>, w: Array1<'py, f64>, r: Array1<'py, f64>,
    mut matrix: PyReadwriteArray2<'py, f64>, mut vector: PyReadwriteArray1<'py, f64>,
) -> PyResult<()> {
    let [n, k] = d.shape().try_into().unwrap();
    check(w.len() == n && r.len() == n && matrix.shape() == [k, k] && vector.len() == k, "sizes")?;
    let (d, w, r) = (d.as_slice()?, w.as_slice()?, r.as_slice()?);
    let (matrix, vector) = (matrix.as_slice_mut()?, vector.as_slice_mut()?);
    py.detach(|| normal::equations(d, w, r, matrix, vector));
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
/// The peaks of a powder pattern, one after the other: a row of values, or five with derivatives.
fn fill_peaks<'py>(
    py: Python<'py>, x: Array1<'py, f64>, position: Array1<'py, f64>, width: Array1<'py, f64>,
    eta: Array1<'py, f64>, slopes: Option<Array2<'py, f64>>, first: Array1<'py, i64>,
    start: Array1<'py, i64>, nodes: Array1<'py, i64>, axial: Array2<'py, f64>,
    skew: Option<Array2<'py, f64>>, mut out: PyReadwriteArray2<'py, f64>,
) -> PyResult<()> {
    let n = position.len();
    let (x, first, start, nodes) =
        (x.as_slice()?, first.as_slice()?, start.as_slice()?, nodes.as_slice()?);
    check(width.len() == n && eta.len() == n && first.len() == n, "peaks")?;
    check(start.len() == n + 1 && nodes.len() == n + 1, "peaks")?;
    check(start[0] == 0 && start.is_sorted() && nodes[0] == 0 && nodes.is_sorted(), "ranges")?;
    check(
        (0..n).all(|k| first[k] >= 0 && first[k] + start[k + 1] - start[k] <= x.len() as i64),
        "ranges",
    )?;
    let size = start[n] as usize;
    check(axial.shape() == [nodes[n] as usize, 4], "nodes")?;
    let rows = match (&slopes, &skew) {
        (None, _) => 1,
        (_, None) => 5,
        _ => 9,
    };
    check(out.shape() == [rows, size], "the result")?;
    if let Some(v) = &skew {
        check(v.shape() == [n, 6], "asymmetry")?;
    }
    if let Some(v) = &slopes {
        check(v.shape() == [n, 4], "slopes")?;
    }
    let peaks = profile::Peaks {
        x,
        position: position.as_slice()?,
        width: width.as_slice()?,
        eta: eta.as_slice()?,
        slopes: match &slopes {
            Some(v) => v.as_slice()?,
            None => &[],
        },
        first,
        start,
        nodes,
        axial: axial.as_slice()?,
        skew: match &skew {
            Some(v) => v.as_slice()?,
            None => &[],
        },
    };
    let out = profile::Out(out.as_slice_mut()?.as_mut_ptr(), size);
    py.detach(|| profile::fill(&peaks, out));
    Ok(())
}

#[pyfunction]
/// Peaks for time of flight, see tof.rs. `peaks` has nine columns.
fn fill_tof<'py>(
    py: Python<'py>, x: Array1<'py, f64>, peaks: Array2<'py, f64>, first: Array1<'py, i64>,
    start: Array1<'py, i64>, erfcx: Array2<'py, f64>, e1: Array2<'py, f64>,
    mut out: PyReadwriteArray2<'py, f64>, mirrored: bool,
) -> PyResult<()> {
    let n = first.len();
    let (x, first, start) = (x.as_slice()?, first.as_slice()?, start.as_slice()?);
    check(peaks.shape() == [n, 9] && start.len() == n + 1, "peaks")?;
    check(start[0] == 0 && start.is_sorted(), "ranges")?;
    check(
        (0..n).all(|k| first[k] >= 0 && first[k] + start[k + 1] - start[k] <= x.len() as i64),
        "ranges",
    )?;
    let (rows, size) = (out.shape()[0], start[n] as usize);
    check((rows == 1 || rows == 6) && out.shape()[1] == size, "the result")?;
    check(erfcx.shape()[0] == tof::ERFCX_CELLS && e1.shape()[0] == tof::E1_CELLS, "tables")?;
    let tables = tof::Tables {
        erfcx_terms: erfcx.shape()[1],
        e1_terms: e1.shape()[1] / 2,
        erfcx: erfcx.as_slice()?,
        e1: e1.as_slice()?,
    };
    let peaks = tof::Peaks {
        x, peaks: peaks.as_slice()?, first, start, tables, derivatives: rows == 6,
        mirrored,
    };
    let out = profile::Out(out.as_slice_mut()?.as_mut_ptr(), size);
    py.detach(|| tof::fill(&peaks, out));
    Ok(())
}

#[pyfunction]
/// out (k, rows): a sparse matrix, by columns with rising row numbers, times v (columns, k)
fn times<'py>(
    py: Python<'py>, values: Array1<'py, f64>, rows: Array1<'py, i32>, start: Array1<'py, i32>,
    v: Array2<'py, f64>, mut out: PyReadwriteArray2<'py, f64>,
) -> PyResult<()> {
    let (k, n) = (out.shape()[0], out.shape()[1]);
    check(start.len() == v.shape()[0] + 1 && v.shape()[1] == k, "sizes")?;
    let (values, rows, start) = (values.as_slice()?, rows.as_slice()?, start.as_slice()?);
    let size = start[start.len() - 1] as usize;
    check(start[0] == 0 && start.is_sorted(), "columns")?;
    check(size == rows.len() && size == values.len(), "sizes")?;
    let (v, out) = (v.as_slice()?, out.as_slice_mut()?);
    if n == 0 || k == 0 {
        return Ok(());
    }
    py.detach(|| bands::times(values, rows, start, v, n, out));
    Ok(())
}

/// The sums of waves c exp(-2 pi i k.x) at each point of x: of each group, or with `slopes` the
/// real part of the sum of all, its slopes and its second derivatives.
#[pyfunction]
fn waves<'py>(
    py: Python<'py>, k: Array2<f64>, c: Array2<f64>, start: Vec<usize>, x: Array2<f64>,
    mut out: PyReadwriteArray2<f64>, slopes: bool,
) -> PyResult<()> {
    let (count, dim) = (k.shape()[0], k.shape()[1]);
    let width = if slopes { 1 + dim + dim * dim } else { 2 * start.len().saturating_sub(1) };
    check(
        (1..=6).contains(&dim) && c.shape() == [count, 2] && x.shape()[1] == dim
            && start.first() == Some(&0) && start.last() == Some(&count)
            && start.is_sorted() && out.shape() == [x.shape()[0], width],
        "waves",
    )?;
    let all = density::Waves::new(dim, k.as_slice()?, c.as_slice()?, &start);
    let (x, out) = (x.as_slice()?, out.as_slice_mut()?);
    py.detach(|| if slopes { density::slopes(&all, x, out) } else { density::groups(&all, x, out) });
    Ok(())
}

type WalkAtoms<'py> = (
    PyReadwriteArray2<'py, f64>, Array1<'py, i64>, Array2<'py, f64>, Array2<'py, i64>, f64, usize,
    Array2<'py, f64>,
);
type WalkData<'py> = (
    PyReadwriteArray1<'py, f64>, Array2<'py, f32>, PyReadwriteArray2<'py, f64>, Array2<'py, i64>,
    Array1<'py, i64>, Array2<'py, f64>, Array2<'py, f64>, Array2<'py, f32>,
);
type WalkFit<'py> = (
    PyReadwriteArray1<'py, f64>, Array1<'py, f64>, Array1<'py, i64>, PyReadwriteArray1<'py, f64>,
    Array2<'py, f64>, usize, usize,
);
type WalkTies<'py> = (Array2<'py, i64>, Array2<'py, f64>, Array2<'py, i64>, Array2<'py, f64>);
type WalkMovers<'py> = (
    Array1<'py, i64>, Array1<'py, i64>, Array1<'py, f64>, Array1<'py, f64>, Array1<'py, i64>,
    Array1<'py, i64>, f64,
);

/// Random moves of a box of atoms towards measured curves, see wander.rs: (accepted, refused).
#[pyfunction]
fn walk<'py>(
    py: Python<'py>, mut atoms: WalkAtoms<'py>, mut data: WalkData<'py>, mut fit: WalkFit<'py>,
    ties: WalkTies<'py>, movers: WalkMovers<'py>, u: Array2<'py, f64>,
) -> PyResult<(usize, usize)> {
    let (n, elements) = (atoms.1.len(), atoms.3.shape()[0]);
    let below = |v: &[i64], top: usize| v.iter().all(|&i| i >= 0 && (i as usize) < top);
    let blocks = fit.3.len();
    let ends = fit.2.as_slice()?;
    let (length, split) = (fit.0.len(), data.1.shape()[1]);
    check(
        atoms.0.shape() == [n, 3] && atoms.2.shape() == [3, 3] && atoms.4 > 0.0
            && atoms.3.shape() == [elements, elements] && atoms.6.shape() == [elements, elements]
            && below(atoms.1.as_slice()?, elements)
            && below(atoms.3.as_slice()?, data.0.len() / atoms.5.max(1)),
        "walk: atoms",
    )?;
    let (waves, peaks) = (data.3.shape()[0], data.2.shape()[0]);
    check(
        data.0.len() % atoms.5.max(1) == 0 && data.1.shape()[0] == data.0.len()
            && data.2.shape()[1] == 2 && data.3.shape()[1] == 3 && data.4.len() == waves
            && data.5.shape() == [waves, 4] && data.6.shape() == [elements, peaks]
            && data.7.shape() == [peaks, length - split.min(length)] && split <= length
            && below(data.4.as_slice()?, peaks),
        "walk: data",
    )?;
    check(
        fit.1.len() == length && ends.len() == blocks + 1 && ends[0] == 0 && ends.is_sorted()
            && ends[blocks] as usize == length && fit.4.shape() == [blocks, 2] && fit.5 > 0,
        "walk: fit",
    )?;
    check(
        ties.0.shape()[1] == 2 && ties.1.shape() == [ties.0.shape()[0], 5]
            && ties.2.shape()[1] == 3 && ties.3.shape() == [ties.2.shape()[0], 2]
            && below(ties.0.as_slice()?, n) && below(ties.2.as_slice()?, n),
        "walk: bonds",
    )?;
    let (start, count) = (movers.0.as_slice()?, movers.2.len());
    let swaps = !movers.4.is_empty() && !movers.5.is_empty();
    check(
        start.len() == count + 1 && start[0] == 0 && start.is_sorted()
            && start[count] as usize == movers.1.len() && movers.3.len() == count
            && below(movers.1.as_slice()?, n) && below(movers.4.as_slice()?, n)
            && below(movers.5.as_slice()?, n) && (count > 0 || movers.6 >= 1.0)
            && (movers.6 <= 0.0 || swaps) && u.shape()[1] == 7,
        "walk: movers",
    )?;
    let atoms = wander::Atoms {
        x: atoms.0.as_slice_mut()?, kind: atoms.1.as_slice()?, direct: atoms.2.as_slice()?,
        pair: atoms.3.as_slice()?, step: atoms.4, bins: atoms.5, closest: atoms.6.as_slice()?,
    };
    let data = wander::Data {
        h: data.0.as_slice_mut()?, columns: data.1.as_slice()?, f: data.2.as_slice_mut()?,
        waves: data.3.as_slice()?, of: data.4.as_slice()?, turns: data.5.as_slice()?,
        factors: data.6.as_slice()?, rows: data.7.as_slice()?,
    };
    let fit = wander::Fit {
        m: fit.0.as_slice_mut()?, target: fit.1.as_slice()?, ends,
        scale: fit.3.as_slice_mut()?, span: fit.4.as_slice()?, refit: fit.5, since: fit.6,
    };
    let ties = wander::Ties {
        pairs: ties.0.as_slice()?, bond: ties.1.as_slice()?, triples: ties.2.as_slice()?,
        angle: ties.3.as_slice()?,
    };
    let movers = wander::Movers {
        start, members: movers.1.as_slice()?, shift: movers.2.as_slice()?,
        turn: movers.3.as_slice()?, swap: (movers.4.as_slice()?, movers.5.as_slice()?),
        share: movers.6,
    };
    let u = u.as_slice()?;
    Ok(py.detach(|| wander::walk(atoms, data, fit, ties, &movers, u)))
}

/// The transmission for each row of `source` and `beam`, see absorb.rs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn transmission<'py>(
    py: Python<'py>, normal: Vec<[f64; 3]>, distance: Vec<f64>, round: Vec<[f64; 3]>, radius: f64,
    mu: f64, points: Array2<f64>, weight: Array1<f64>, source: Array2<f64>, beam: Array2<f64>,
    mut out: PyReadwriteArray1<f64>,
) -> PyResult<()> {
    let n = out.len();
    check(normal.len() == distance.len() && round.len() <= 3, "the body")?;
    check(points.shape() == [weight.len(), 3], "points")?;
    check(source.shape() == [n, 3] && beam.shape() == [n, 3], "directions")?;
    let body = absorb::Body { normal: &normal, distance: &distance, round: &round, radius };
    let (points, weight) = (points.as_slice()?, weight.as_slice()?);
    let (source, beam, out) = (source.as_slice()?, beam.as_slice()?, out.as_slice_mut()?);
    py.detach(|| absorb::transmission(&body, mu, points, weight, source, beam, out));
    Ok(())
}

/// The density of free atoms, see shells.rs: at the distances r, or if `x` and `places` are
/// given at the points x of the atoms there within `reach`.
#[pyfunction]
#[pyo3(signature = (pieces, count, first, step, end, out, r=None, atoms=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn shell_density<'py>(
    py: Python<'py>, pieces: PyReadonlyArray3<f64>, count: Array1<f64>, first: f64, step: f64,
    end: f64, mut out: PyReadwriteArray1<f64>, r: Option<Array1<f64>>,
    atoms: Option<(Array2<f64>, Array2<f64>, f64, f64)>,
) -> PyResult<()> {
    let n = count.len();
    check(n > 0 && pieces.shape()[0] > 0 && pieces.shape()[1..] == [n, 6], "subshells")?;
    let shells = shells::Shells {
        first, step, pieces: pieces.as_slice()?, count: count.as_slice()?, end,
    };
    if let Some(r) = &r {
        check(r.len() == out.len(), "distances")?;
        let (r, out) = (r.as_slice()?, out.as_slice_mut()?);
        py.detach(|| shells.density(r, out));
    } else if let Some((x, places, reach, unit)) = &atoms {
        check(x.shape() == [out.len(), 3] && places.shape()[1] == 3, "points")?;
        let (x, places, out) = (x.as_slice()?, places.as_slice()?, out.as_slice_mut()?);
        py.detach(|| shells.atoms(x, places, *reach, *unit, out));
    }
    Ok(())
}

/// The tridiagonal matrices of Gauss rules, see rules.rs.
#[pyfunction]
fn tridiagonal<'py>(
    py: Python<'py>, x: Array2<f64>, q: Array2<f64>, mut diagonal: PyReadwriteArray2<f64>,
    mut beside: PyReadwriteArray2<f64>,
) -> PyResult<()> {
    let [rows, n] = diagonal.shape().try_into().unwrap();
    check(x.shape() == q.shape() && x.shape()[0] == rows && x.shape()[1] > 0 && n > 0, "points")?;
    check(beside.shape() == [rows, n], "beside")?;
    let (x, q) = (x.as_slice()?, q.as_slice()?);
    let (diagonal, beside) = (diagonal.as_slice_mut()?, beside.as_slice_mut()?);
    py.detach(|| rules::tridiagonal(x, q, n, diagonal, beside));
    Ok(())
}

/// Unpacks an image of a mar345, see pixels.rs.
#[pyfunction]
fn pck(py: Python<'_>, data: &[u8], mut out: PyReadwriteArray2<'_, f32>) -> PyResult<bool> {
    let cols = out.shape()[1];
    check(cols > 1, "columns")?;
    let out = out.as_slice_mut()?;
    Ok(py.detach(|| pixels::pck(data, cols, out)))
}

/// An image in bins of 2theta and azimuth, see rings.rs. `plane` holds the vectors of its columns
/// and rows, the corner, the normal and (depth, pixel size along a row, along a
/// column), then (the place of the beam, curve).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cake<'py>(
    py: Python<'py>, image: Array2<'py, f32>, used: Option<Array2<'py, bool>>,
    plane: Array2<'py, f64>, tth: rings::Bins, azimuth: rings::Bins, split: usize,
    mut out: PyReadwriteArray3<'py, f64>,
) -> PyResult<()> {
    let cols = image.shape()[1];
    check(plane.shape() == [6, 3], "plane")?;
    check(used.as_ref().is_none_or(|u| u.shape() == image.shape()), "pixels in use")?;
    check(out.shape() == [azimuth.2, tth.2, 3] && split > 0, "bins")?;
    check(tth.1 > 0.0 && azimuth.1 > 0.0 && cols > 0, "bins")?;
    let p = plane.as_slice()?;
    let row = |k: usize| [p[3 * k], p[3 * k + 1], p[3 * k + 2]];
    let plane = rings::Plane {
        u: row(0),
        v: row(1),
        o: row(2),
        normal: row(3),
        depth: p[12],
        pixel: [p[13], p[14]],
        beam: [p[15], p[16]],
        curve: p[17],
    };
    let (image, out) = (image.as_slice()?, out.as_slice_mut()?);
    let used = used.as_ref().map(|u| u.as_slice()).transpose()?;
    py.detach(|| rings::cake(image, cols, used, &plane, tth, azimuth, split, out));
    Ok(())
}

/// Sums over columns of `count` layers, `steps` (points, layers, layers) from one to the next and
/// `amplitudes` (points, 2, layers).
#[pyfunction]
fn columns<'py>(
    py: Python<'py>, steps: PyReadonlyArray3<'py, Complex>,
    amplitudes: PyReadonlyArray3<'py, Complex>, count: usize,
    mut out: PyReadwriteArray3<'py, Complex>,
) -> PyResult<()> {
    let [points, layers, across] = steps.shape().try_into().unwrap();
    check(layers == across && (1..=stacks::WIDEST).contains(&layers) && count > 0, "layers")?;
    check(amplitudes.shape() == [points, 2, layers] && out.shape() == [points, 2, layers],
          "amplitudes")?;
    let (t, f, out) = (steps.as_slice()?, amplitudes.as_slice()?, out.as_slice_mut()?);
    py.detach(|| stacks::columns(t, f, layers, count, out));
    Ok(())
}

#[pymodule]
fn _kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Crystal>()?;
    m.add_function(wrap_pyfunction!(normal_equations, m)?)?;
    m.add_function(wrap_pyfunction!(fill_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(fill_tof, m)?)?;
    m.add_function(wrap_pyfunction!(times, m)?)?;
    m.add_function(wrap_pyfunction!(waves, m)?)?;
    m.add_function(wrap_pyfunction!(transmission, m)?)?;
    m.add_function(wrap_pyfunction!(tridiagonal, m)?)?;
    m.add_function(wrap_pyfunction!(cake, m)?)?;
    m.add_function(wrap_pyfunction!(pck, m)?)?;
    m.add_function(wrap_pyfunction!(walk, m)?)?;
    m.add_function(wrap_pyfunction!(columns, m)?)?;
    m.add_function(wrap_pyfunction!(shell_density, m)?)?;
    measure::add(m)
}
