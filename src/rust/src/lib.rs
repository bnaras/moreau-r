// R bindings for the Moreau CPU solver.
//
// Two solvers are bound, with the same methods and the same result layout:
//
//   MoreauSolver     the interior point method: `moreau::solver::CompiledSolver`,
//                    the struct that Moreau's Python package uses for both
//                    single problems and batches
//   MoreauActiveSet  the active-set method for quadratic programs: the C++
//                    solver in `src/active_set/`, reached through the wrapper
//                    in `active_set_ffi.rs`
//
// All matrix data crosses the boundary in CSR form with 0-based indices, and
// all batched vectors are flat, one problem after the other.
//
// The R code in `R/` is responsible for validating user input and for
// building canonical CSR structure. The functions here check only what is
// needed for memory safety and for a clear error message.

#![allow(non_snake_case)]

// The wrapper of the C++ active-set solver, from the `moreau-cpu` crate. That
// crate compiles it only together with a cmake build of the C++ code; here R
// compiles the C++ code, so the wrapper is part of this crate. Not all of it
// is used.
#[allow(dead_code)]
mod active_set_ffi;

use std::sync::OnceLock;
use std::time::Instant;

use savvy::savvy;
use savvy::{
    IntegerSexp, ListSexp, LogicalSexp, NotAvailableValue, NumericScalar, OwnedIntegerSexp,
    OwnedListSexp, OwnedLogicalSexp, OwnedRealSexp, OwnedStringSexp, RealSexp, Sexp,
};

use active_set_ffi::{moreau_as_diff_method_t, ActiveSetSettings, ActiveSetSolver};
use moreau::solver::{
    CompiledSolver, DefaultSettings, DefaultSolution, DiffMethod, SupportedConeT, SupportedXConeT,
    UpstreamGradients,
};

// Cone type codes shared with `R/cones.R`.
const CONE_ZERO: i32 = 0;
const CONE_NONNEG: i32 = 1;
const CONE_SOC: i32 = 2;
const CONE_PSD: i32 = 3;
const CONE_EXP: i32 = 4;
const CONE_POWER: i32 = 5;
const CONE_GEN_POWER: i32 = 6;

fn err<T: ToString>(msg: T) -> savvy::Error {
    savvy::Error::new(msg.to_string())
}

// ---------------------------------------------------------------------------
// Conversions from R values
// ---------------------------------------------------------------------------

fn to_usize(v: i32, what: &str) -> savvy::Result<usize> {
    usize::try_from(v).map_err(|_| err(format!("{what} must be nonnegative, got {v}")))
}

fn to_usize_vec(x: &IntegerSexp, what: &str) -> savvy::Result<Vec<usize>> {
    x.as_slice()
        .iter()
        .map(|&v| to_usize(v, what))
        .collect::<savvy::Result<Vec<usize>>>()
}

fn scalar_f64(v: Sexp, name: &str) -> savvy::Result<f64> {
    let s = NumericScalar::try_from(v)
        .map_err(|_| err(format!("setting '{name}' must be a single number")))?;
    Ok(s.as_f64())
}

fn scalar_u32(v: Sexp, name: &str) -> savvy::Result<u32> {
    let s = NumericScalar::try_from(v)
        .map_err(|_| err(format!("setting '{name}' must be a single whole number")))?;
    let u = s
        .as_usize()
        .map_err(|_| err(format!("setting '{name}' must be a nonnegative whole number")))?;
    u32::try_from(u).map_err(|_| err(format!("setting '{name}' is too large")))
}

fn scalar_bool(v: Sexp, name: &str) -> savvy::Result<bool> {
    bool::try_from(v).map_err(|_| err(format!("setting '{name}' must be TRUE or FALSE")))
}

fn scalar_string(v: Sexp, name: &str) -> savvy::Result<String> {
    let s = <&str>::try_from(v)
        .map_err(|_| err(format!("setting '{name}' must be a single string")))?;
    Ok(s.to_string())
}

// ---------------------------------------------------------------------------
// Cones
// ---------------------------------------------------------------------------

// Slack cones arrive as three parallel vectors in solver row order plus one
// flat vector of exponents:
//   types   cone type code
//   dims    zero, nonneg, soc: number of rows; psd: matrix side;
//           gen_power: dimension of the norm-bounded part; otherwise unused
//   nalpha  number of exponents this cone takes from `alphas`
//           (power: 1; gen_power: its number of exponents; otherwise 0)
// Returns the cones and the number of constraint rows they take.
fn parse_cones(
    types: &IntegerSexp,
    dims: &IntegerSexp,
    nalpha: &IntegerSexp,
    alphas: &RealSexp,
) -> savvy::Result<(Vec<SupportedConeT<f64>>, usize)> {
    let types = types.as_slice();
    let dims = dims.as_slice();
    let nalpha = nalpha.as_slice();
    let alphas = alphas.as_slice();

    if dims.len() != types.len() || nalpha.len() != types.len() {
        return Err(err("cone type, dimension and exponent-count vectors differ in length"));
    }

    let mut cones = Vec::with_capacity(types.len());
    let mut rows = 0usize;
    let mut next_alpha = 0usize;
    for i in 0..types.len() {
        let dim = to_usize(dims[i], "a cone dimension")?;
        let na = to_usize(nalpha[i], "a cone exponent count")?;
        if next_alpha + na > alphas.len() {
            return Err(err("cone exponent vector is shorter than the cones require"));
        }
        let a = &alphas[next_alpha..next_alpha + na];
        next_alpha += na;

        let (cone, cone_rows) = match types[i] {
            CONE_ZERO => (SupportedConeT::ZeroConeT(dim), dim),
            CONE_NONNEG => (SupportedConeT::NonnegativeConeT(dim), dim),
            CONE_SOC => (SupportedConeT::SecondOrderConeT(dim), dim),
            CONE_PSD => (SupportedConeT::PSDTriangleConeT(dim), dim * (dim + 1) / 2),
            CONE_EXP => (SupportedConeT::ExponentialConeT(), 3),
            CONE_POWER => {
                if na != 1 {
                    return Err(err("a power cone takes exactly one exponent"));
                }
                (SupportedConeT::PowerConeT(a[0]), 3)
            }
            CONE_GEN_POWER => (SupportedConeT::GenPowerConeT(a.to_vec(), dim), na + dim),
            other => return Err(err(format!("unknown cone type code {other}"))),
        };
        cones.push(cone);
        rows += cone_rows;
    }
    if next_alpha != alphas.len() {
        return Err(err("cone exponent vector is longer than the cones require"));
    }
    Ok((cones, rows))
}

// Check that row offsets and column indices describe a CSR matrix with
// `nrow` rows and `ncol` columns.
fn check_csr(
    row_offsets: &[usize],
    col_indices: &[usize],
    nrow: usize,
    ncol: usize,
    what: &str,
) -> savvy::Result<()> {
    if row_offsets.len() != nrow + 1 {
        return Err(err(format!("{what} must have one row offset per row plus one")));
    }
    if row_offsets[0] != 0 || row_offsets[nrow] != col_indices.len() {
        return Err(err(format!(
            "the row offsets of {what} do not match its number of entries"
        )));
    }
    if row_offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(err(format!("the row offsets of {what} must not decrease")));
    }
    if col_indices.iter().any(|&j| j >= ncol) {
        return Err(err(format!("a column index of {what} is out of range")));
    }
    Ok(())
}

// Direct cones constrain entries of x itself and take no rows of A. They
// arrive as four parallel vectors, one entry per cone, plus two flat vectors:
//   types    cone type code (the zero cone is not a direct cone)
//   nidx     number of entries this cone takes from `indices`
//   dims     psd: matrix side; gen_power: dimension of the norm-bounded
//            part; otherwise unused
//   nalpha   number of exponents this cone takes from `alphas`
//   indices  0-based positions in x, cone after cone, in cone-internal order
//   alphas   exponents, cone after cone
// Every index must lie below `n`, and no index may appear twice.
fn parse_dir_cones(
    n: usize,
    types: &IntegerSexp,
    nidx: &IntegerSexp,
    dims: &IntegerSexp,
    nalpha: &IntegerSexp,
    indices: &IntegerSexp,
    alphas: &RealSexp,
) -> savvy::Result<Vec<SupportedXConeT>> {
    let types = types.as_slice();
    let nidx = nidx.as_slice();
    let dims = dims.as_slice();
    let nalpha = nalpha.as_slice();
    let indices = indices.as_slice();
    let alphas = alphas.as_slice();

    if nidx.len() != types.len() || dims.len() != types.len() || nalpha.len() != types.len() {
        return Err(err(
            "direct cone type, index-count, dimension and exponent-count vectors differ in length",
        ));
    }

    let mut used = vec![false; n];
    let mut cones = Vec::with_capacity(types.len());
    let mut next_index = 0usize;
    let mut next_alpha = 0usize;
    for i in 0..types.len() {
        let ni = to_usize(nidx[i], "a direct cone index count")?;
        let dim = to_usize(dims[i], "a direct cone dimension")?;
        let na = to_usize(nalpha[i], "a direct cone exponent count")?;
        if next_index + ni > indices.len() {
            return Err(err("direct cone index vector is shorter than the cones require"));
        }
        if next_alpha + na > alphas.len() {
            return Err(err("direct cone exponent vector is shorter than the cones require"));
        }
        let mut ix = Vec::with_capacity(ni);
        for &v in &indices[next_index..next_index + ni] {
            let j = to_usize(v, "a direct cone index")?;
            if j >= n {
                return Err(err(format!(
                    "direct cone index {j} is out of range for {n} variables"
                )));
            }
            if used[j] {
                return Err(err(format!("direct cone index {j} appears more than once")));
            }
            used[j] = true;
            ix.push(j);
        }
        let a = &alphas[next_alpha..next_alpha + na];
        next_index += ni;
        next_alpha += na;

        let cone = match types[i] {
            CONE_NONNEG => SupportedXConeT::NonnegativeXConeT(ix),
            CONE_SOC => SupportedXConeT::SecondOrderXConeT(ix),
            CONE_PSD => {
                if ni != dim * (dim + 1) / 2 {
                    return Err(err(
                        "a direct positive semidefinite cone of side k takes k (k + 1) / 2 indices",
                    ));
                }
                SupportedXConeT::PSDTriangleXConeT(ix, dim)
            }
            CONE_EXP => {
                if ni != 3 {
                    return Err(err("a direct exponential cone takes exactly 3 indices"));
                }
                SupportedXConeT::ExponentialXConeT(ix)
            }
            CONE_POWER => {
                if ni != 3 || na != 1 {
                    return Err(err(
                        "a direct power cone takes exactly 3 indices and one exponent",
                    ));
                }
                SupportedXConeT::PowerXConeT(ix, a[0])
            }
            CONE_GEN_POWER => {
                if ni != na + dim {
                    return Err(err(
                        "a direct generalized power cone takes one index per exponent plus its second dimension",
                    ));
                }
                SupportedXConeT::GenPowerXConeT(ix, a.to_vec(), dim)
            }
            other => return Err(err(format!("unknown direct cone type code {other}"))),
        };
        cones.push(cone);
    }
    if next_index != indices.len() {
        return Err(err("direct cone index vector is longer than the cones require"));
    }
    if next_alpha != alphas.len() {
        return Err(err("direct cone exponent vector is longer than the cones require"));
    }
    Ok(cones)
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

fn diff_method_from_str(s: &str) -> savvy::Result<DiffMethod> {
    match s {
        "auto" => Ok(DiffMethod::Auto),
        "smoothed" => Ok(DiffMethod::Smoothed),
        "exact" => Ok(DiffMethod::Exact),
        other => Err(err(format!(
            "setting 'diff_method' must be \"auto\", \"smoothed\" or \"exact\", got \"{other}\""
        ))),
    }
}

fn diff_method_to_str(m: DiffMethod) -> &'static str {
    match m {
        DiffMethod::Auto => "auto",
        DiffMethod::Smoothed => "smoothed",
        DiffMethod::Exact => "exact",
    }
}

// Build solver settings from two named R lists. A name that is not known
// here is an error: a setting is never dropped silently.
fn build_settings(top: &ListSexp, ipm: &ListSexp) -> savvy::Result<DefaultSettings<f64>> {
    let mut s = DefaultSettings::<f64>::default();

    for (name, value) in top.iter() {
        match name {
            "max_iter" => s.max_iter = scalar_u32(value, name)?,
            "time_limit" => s.time_limit = scalar_f64(value, name)?,
            "verbose" => s.verbose = scalar_bool(value, name)?,
            "yolo" => s.yolo = scalar_bool(value, name)?,
            "yolo_num_iters" => s.yolo_num_iters = scalar_u32(value, name)?,
            other => return Err(err(format!("unknown solver setting '{other}'"))),
        }
    }

    for (name, value) in ipm.iter() {
        match name {
            "tol_gap_abs" => s.ipm.tol_gap_abs = scalar_f64(value, name)?,
            "tol_gap_rel" => s.ipm.tol_gap_rel = scalar_f64(value, name)?,
            "tol_feas" => s.ipm.tol_feas = scalar_f64(value, name)?,
            "tol_infeas_abs" => s.ipm.tol_infeas_abs = scalar_f64(value, name)?,
            "tol_infeas_rel" => s.ipm.tol_infeas_rel = scalar_f64(value, name)?,
            "tol_ktratio" => s.ipm.tol_ktratio = scalar_f64(value, name)?,
            "reduced_tol_gap_abs" => s.ipm.reduced_tol_gap_abs = scalar_f64(value, name)?,
            "reduced_tol_gap_rel" => s.ipm.reduced_tol_gap_rel = scalar_f64(value, name)?,
            "reduced_tol_feas" => s.ipm.reduced_tol_feas = scalar_f64(value, name)?,
            "reduced_tol_infeas_abs" => s.ipm.reduced_tol_infeas_abs = scalar_f64(value, name)?,
            "reduced_tol_infeas_rel" => s.ipm.reduced_tol_infeas_rel = scalar_f64(value, name)?,
            "reduced_tol_ktratio" => s.ipm.reduced_tol_ktratio = scalar_f64(value, name)?,
            "max_step_fraction" => s.ipm.max_step_fraction = scalar_f64(value, name)?,
            "equilibrate_enable" => s.ipm.equilibrate_enable = scalar_bool(value, name)?,
            "presolve_enable" => s.ipm.presolve_enable = scalar_bool(value, name)?,
            "direct_solve_method" => s.ipm.direct_solve_method = scalar_string(value, name)?,
            "max_threads" => s.ipm.max_threads = scalar_u32(value, name)?,
            "diff_method" => {
                s.ipm.diff_method = diff_method_from_str(&scalar_string(value, name)?)?
            }
            "diff_smoothing_mu" => s.ipm.diff_smoothing_mu = scalar_f64(value, name)?,
            "diff_smoothing_step_factor" => {
                s.ipm.diff_smoothing_step_factor = scalar_f64(value, name)?
            }
            "chordal_decomposition_enable" => {
                s.ipm.chordal_decomposition_enable = scalar_bool(value, name)?
            }
            "chordal_decomposition_merge_method" => {
                s.ipm.chordal_decomposition_merge_method = scalar_string(value, name)?
            }
            other => return Err(err(format!("unknown interior point setting '{other}'"))),
        }
    }

    Ok(s)
}

fn real1(v: f64) -> savvy::Result<OwnedRealSexp> {
    let mut out = OwnedRealSexp::new(1)?;
    out[0] = v;
    Ok(out)
}

fn int1(v: u32) -> savvy::Result<OwnedIntegerSexp> {
    let mut out = OwnedIntegerSexp::new(1)?;
    out[0] = i32::try_from(v).map_err(|_| err("integer setting does not fit an R integer"))?;
    Ok(out)
}

// Seconds since the first call, on a clock that never goes back. The R code
// times the steps it runs itself with it: R's `proc.time()` counts in
// milliseconds, which reads 0 for the construction of a small problem.
#[savvy]
fn moreau_clock() -> savvy::Result<Sexp> {
    static START: OnceLock<Instant> = OnceLock::new();
    real1(START.get_or_init(Instant::now).elapsed().as_secs_f64())?.into()
}

// The default settings of the Rust solver, with the names `build_settings`
// accepts. The R package compares its own defaults against these in a test.
#[savvy]
fn moreau_rust_default_settings() -> savvy::Result<Sexp> {
    let s = DefaultSettings::<f64>::default();

    let mut top = OwnedListSexp::new(5, true)?;
    top.set_name_and_value(0, "max_iter", int1(s.max_iter)?)?;
    top.set_name_and_value(1, "time_limit", real1(s.time_limit)?)?;
    top.set_name_and_value(2, "verbose", OwnedLogicalSexp::try_from_scalar(s.verbose)?)?;
    top.set_name_and_value(3, "yolo", OwnedLogicalSexp::try_from_scalar(s.yolo)?)?;
    top.set_name_and_value(4, "yolo_num_iters", int1(s.yolo_num_iters)?)?;

    let i = &s.ipm;
    let mut ipm = OwnedListSexp::new(22, true)?;
    ipm.set_name_and_value(0, "tol_gap_abs", real1(i.tol_gap_abs)?)?;
    ipm.set_name_and_value(1, "tol_gap_rel", real1(i.tol_gap_rel)?)?;
    ipm.set_name_and_value(2, "tol_feas", real1(i.tol_feas)?)?;
    ipm.set_name_and_value(3, "tol_infeas_abs", real1(i.tol_infeas_abs)?)?;
    ipm.set_name_and_value(4, "tol_infeas_rel", real1(i.tol_infeas_rel)?)?;
    ipm.set_name_and_value(5, "tol_ktratio", real1(i.tol_ktratio)?)?;
    ipm.set_name_and_value(6, "reduced_tol_gap_abs", real1(i.reduced_tol_gap_abs)?)?;
    ipm.set_name_and_value(7, "reduced_tol_gap_rel", real1(i.reduced_tol_gap_rel)?)?;
    ipm.set_name_and_value(8, "reduced_tol_feas", real1(i.reduced_tol_feas)?)?;
    ipm.set_name_and_value(9, "reduced_tol_infeas_abs", real1(i.reduced_tol_infeas_abs)?)?;
    ipm.set_name_and_value(10, "reduced_tol_infeas_rel", real1(i.reduced_tol_infeas_rel)?)?;
    ipm.set_name_and_value(11, "reduced_tol_ktratio", real1(i.reduced_tol_ktratio)?)?;
    ipm.set_name_and_value(12, "max_step_fraction", real1(i.max_step_fraction)?)?;
    ipm.set_name_and_value(
        13,
        "equilibrate_enable",
        OwnedLogicalSexp::try_from_scalar(i.equilibrate_enable)?,
    )?;
    ipm.set_name_and_value(
        14,
        "direct_solve_method",
        OwnedStringSexp::try_from_scalar(&i.direct_solve_method)?,
    )?;
    ipm.set_name_and_value(15, "max_threads", int1(i.max_threads)?)?;
    ipm.set_name_and_value(
        16,
        "diff_method",
        OwnedStringSexp::try_from_scalar(diff_method_to_str(i.diff_method))?,
    )?;
    ipm.set_name_and_value(17, "diff_smoothing_mu", real1(i.diff_smoothing_mu)?)?;
    ipm.set_name_and_value(
        18,
        "diff_smoothing_step_factor",
        real1(i.diff_smoothing_step_factor)?,
    )?;
    ipm.set_name_and_value(
        19,
        "chordal_decomposition_enable",
        OwnedLogicalSexp::try_from_scalar(i.chordal_decomposition_enable)?,
    )?;
    ipm.set_name_and_value(
        20,
        "chordal_decomposition_merge_method",
        OwnedStringSexp::try_from_scalar(&i.chordal_decomposition_merge_method)?,
    )?;
    ipm.set_name_and_value(
        21,
        "presolve_enable",
        OwnedLogicalSexp::try_from_scalar(i.presolve_enable)?,
    )?;

    let mut out = OwnedListSexp::new(2, true)?;
    out.set_name_and_value(0, "settings", top)?;
    out.set_name_and_value(1, "ipm", ipm)?;
    out.into()
}

// ---------------------------------------------------------------------------
// Solutions
// ---------------------------------------------------------------------------

// Pack the solutions of a batch into one R list. Vectors are flat, one
// problem after the other; `status` holds the 0-based codes of
// `moreau::solver::SolverStatus`.
fn pack_solutions(solutions: &[DefaultSolution<f64>]) -> savvy::Result<Sexp> {
    let first = solutions
        .first()
        .ok_or_else(|| err("the solver returned no solution"))?;
    let batch = solutions.len();

    let mut x = Vec::with_capacity(batch * first.x.len());
    let mut z = Vec::with_capacity(batch * first.z.len());
    let mut s = Vec::with_capacity(batch * first.s.len());
    let mut z_x = Vec::with_capacity(batch * first.z_x.len());
    let mut status = OwnedIntegerSexp::new(batch)?;
    let mut iterations = OwnedIntegerSexp::new(batch)?;
    let mut obj_val = OwnedRealSexp::new(batch)?;
    let mut obj_val_dual = OwnedRealSexp::new(batch)?;
    let mut r_prim = OwnedRealSexp::new(batch)?;
    let mut r_dual = OwnedRealSexp::new(batch)?;

    for (i, sol) in solutions.iter().enumerate() {
        x.extend_from_slice(&sol.x);
        z.extend_from_slice(&sol.z);
        s.extend_from_slice(&sol.s);
        z_x.extend_from_slice(&sol.z_x);
        status[i] = sol.status as i32;
        iterations[i] = i32::try_from(sol.iterations)
            .map_err(|_| err("iteration count does not fit an R integer"))?;
        obj_val[i] = sol.obj_val;
        obj_val_dual[i] = sol.obj_val_dual;
        r_prim[i] = sol.r_prim;
        r_dual[i] = sol.r_dual;
    }

    let mut out = OwnedListSexp::new(13, true)?;
    out.set_name_and_value(0, "x", OwnedRealSexp::try_from_slice(x.as_slice())?)?;
    out.set_name_and_value(1, "z", OwnedRealSexp::try_from_slice(z.as_slice())?)?;
    out.set_name_and_value(2, "s", OwnedRealSexp::try_from_slice(s.as_slice())?)?;
    out.set_name_and_value(3, "z_x", OwnedRealSexp::try_from_slice(z_x.as_slice())?)?;
    out.set_name_and_value(4, "status", status)?;
    out.set_name_and_value(5, "obj_val", obj_val)?;
    out.set_name_and_value(6, "obj_val_dual", obj_val_dual)?;
    out.set_name_and_value(7, "iterations", iterations)?;
    out.set_name_and_value(8, "r_prim", r_prim)?;
    out.set_name_and_value(9, "r_dual", r_dual)?;
    out.set_name_and_value(10, "construction_time", real1(first.construction_time)?)?;
    out.set_name_and_value(11, "setup_time", real1(first.setup_time)?)?;
    out.set_name_and_value(12, "solve_time", real1(first.solve_time)?)?;
    out.into()
}

// ---------------------------------------------------------------------------
// The solver object
// ---------------------------------------------------------------------------

#[savvy]
struct MoreauSolver {
    inner: CompiledSolver<f64>,
    // Number of problems the solver was last set up for; 0 before `setup`.
    batch_size: usize,
}

#[savvy]
impl MoreauSolver {
    // Create a solver from the sparsity structure of P and A (CSR, 0-based),
    // the slack cones, the direct cones and the settings. Matrix values come
    // later, in `setup`.
    fn new(
        n: i32,
        m: i32,
        P_row_offsets: IntegerSexp,
        P_col_indices: IntegerSexp,
        A_row_offsets: IntegerSexp,
        A_col_indices: IntegerSexp,
        cone_types: IntegerSexp,
        cone_dims: IntegerSexp,
        cone_nalpha: IntegerSexp,
        cone_alphas: RealSexp,
        dir_types: IntegerSexp,
        dir_nidx: IntegerSexp,
        dir_dims: IntegerSexp,
        dir_nalpha: IntegerSexp,
        dir_indices: IntegerSexp,
        dir_alphas: RealSexp,
        settings: ListSexp,
        ipm_settings: ListSexp,
        num_threads: i32,
        enable_grad: bool,
        b_sparsity_pattern: Option<LogicalSexp>,
    ) -> savvy::Result<Self> {
        let n = to_usize(n, "the number of variables")?;
        let m = to_usize(m, "the number of constraint rows")?;
        let num_threads = to_usize(num_threads, "the number of threads")?;
        if num_threads == 0 {
            return Err(err("the number of threads must be at least 1"));
        }

        let P_ro = to_usize_vec(&P_row_offsets, "a row offset of P")?;
        let P_ci = to_usize_vec(&P_col_indices, "a column index of P")?;
        let A_ro = to_usize_vec(&A_row_offsets, "a row offset of A")?;
        let A_ci = to_usize_vec(&A_col_indices, "a column index of A")?;

        check_csr(&P_ro, &P_ci, n, n, "P")?;
        check_csr(&A_ro, &A_ci, m, n, "A")?;

        let (cones, cone_rows) = parse_cones(&cone_types, &cone_dims, &cone_nalpha, &cone_alphas)?;
        if cone_rows != m {
            return Err(err(format!(
                "the cones take {cone_rows} rows, but there are {m} constraint rows"
            )));
        }
        let dir_cones = parse_dir_cones(
            n,
            &dir_types,
            &dir_nidx,
            &dir_dims,
            &dir_nalpha,
            &dir_indices,
            &dir_alphas,
        )?;
        let settings = build_settings(&settings, &ipm_settings)?;

        let b_pattern: Option<Vec<bool>> = b_sparsity_pattern.map(|p| p.to_vec());
        if let Some(p) = &b_pattern {
            if p.len() != m {
                return Err(err("the sparsity pattern of b must have one entry per constraint row"));
            }
        }

        let inner = CompiledSolver::new_with_b_nnz_mask_and_xcones(
            n,
            m,
            &P_ro,
            &P_ci,
            &A_ro,
            &A_ci,
            &cones,
            &dir_cones,
            settings,
            num_threads,
            enable_grad,
            b_pattern.as_deref(),
        )
        .map_err(err)?;

        Ok(Self {
            inner,
            batch_size: 0,
        })
    }

    // Set the values of P and A (CSR order) for `batch_size` problems. The
    // value vectors are flat: all of problem 1, then all of problem 2, ...
    fn setup(&mut self, P_values: RealSexp, A_values: RealSexp, batch_size: i32) -> savvy::Result<()> {
        let batch_size = to_usize(batch_size, "the batch size")?;
        if batch_size == 0 {
            return Err(err("the batch size must be at least 1"));
        }
        self.inner
            .setup_flat(P_values.as_slice(), A_values.as_slice(), batch_size)
            .map_err(err)?;
        self.batch_size = batch_size;
        Ok(())
    }

    // Set one P and one A (CSR order) that all `batch_size` problems share.
    fn setup_shared(
        &mut self,
        P_values: RealSexp,
        A_values: RealSexp,
        batch_size: i32,
    ) -> savvy::Result<()> {
        let batch_size = to_usize(batch_size, "the batch size")?;
        if batch_size == 0 {
            return Err(err("the batch size must be at least 1"));
        }
        if P_values.len() != self.inner.nnz_P() {
            return Err(err("the shared values of P must have one entry per nonzero of P"));
        }
        if A_values.len() != self.inner.nnz_A() {
            return Err(err("the shared values of A must have one entry per nonzero of A"));
        }
        self.inner
            .setup_shared(P_values.as_slice(), A_values.as_slice(), batch_size);
        self.batch_size = batch_size;
        Ok(())
    }

    // Solve the problems that `setup` prepared, for the given q and b (flat,
    // one problem after the other). The warm start vectors are flat in the
    // same way; x, z and s come together or not at all, and z_x (the duals
    // of the direct cones) is optional on top of them.
    fn solve(
        &self,
        q: RealSexp,
        b: RealSexp,
        warm_x: Option<RealSexp>,
        warm_z: Option<RealSexp>,
        warm_s: Option<RealSexp>,
        warm_z_x: Option<RealSexp>,
    ) -> savvy::Result<Sexp> {
        if self.batch_size == 0 {
            return Err(err("the solver has no matrix values yet: call setup first"));
        }
        let solutions = self
            .inner
            .solve_flat(
                q.as_slice(),
                b.as_slice(),
                self.batch_size,
                warm_x.as_ref().map(|v| v.as_slice()),
                warm_z.as_ref().map(|v| v.as_slice()),
                warm_s.as_ref().map(|v| v.as_slice()),
                warm_z_x.as_ref().map(|v| v.as_slice()),
            )
            .map_err(err)?;
        pack_solutions(&solutions)
    }

    // Gradients of a loss with respect to the problem data, from its
    // gradients with respect to the solution of the last solve (flat, one
    // problem after the other). Returns the gradients with respect to the
    // values of P and A (CSR order), q and b, flat in the same way.
    fn backward(
        &self,
        dx: RealSexp,
        dz: RealSexp,
        ds: RealSexp,
        dz_x: Option<RealSexp>,
    ) -> savvy::Result<Sexp> {
        let batch = self.inner.cache_size();
        if batch == 0 {
            return Err(err("there is no solve to differentiate: call solve first"));
        }
        let (n, m) = self.inner.dims();
        let xn = self.inner.total_xcone_dim();
        let dx = dx.as_slice();
        let dz = dz.as_slice();
        let ds = ds.as_slice();
        if dx.len() != batch * n {
            return Err(err("dx must have one entry per variable and problem"));
        }
        if dz.len() != batch * m || ds.len() != batch * m {
            return Err(err("dz and ds must have one entry per constraint row and problem"));
        }
        let dz_x = dz_x.as_ref().map(|v| v.as_slice());
        if let Some(v) = dz_x {
            if v.len() != batch * xn {
                return Err(err("dz_x must have one entry per direct cone index and problem"));
            }
        }

        let upstream: Vec<UpstreamGradients<f64>> = (0..batch)
            .map(|i| UpstreamGradients {
                dx: dx[i * n..(i + 1) * n].to_vec(),
                ds: ds[i * m..(i + 1) * m].to_vec(),
                dz: dz[i * m..(i + 1) * m].to_vec(),
                dz_x: match dz_x {
                    Some(v) => v[i * xn..(i + 1) * xn].to_vec(),
                    None => Vec::new(),
                },
            })
            .collect();

        let computed = self.inner.backward(&upstream).map_err(err)?;

        let mut dP = Vec::with_capacity(batch * self.inner.nnz_P());
        let mut dq = Vec::with_capacity(batch * n);
        let mut dA = Vec::with_capacity(batch * self.inner.nnz_A());
        let mut db = Vec::with_capacity(batch * m);
        for g in &computed {
            dP.extend_from_slice(&g.dP_values);
            dq.extend_from_slice(&g.dq);
            dA.extend_from_slice(&g.dA_values);
            db.extend_from_slice(&g.db);
        }

        let mut out = OwnedListSexp::new(4, true)?;
        out.set_name_and_value(0, "dP_values", OwnedRealSexp::try_from_slice(dP.as_slice())?)?;
        out.set_name_and_value(1, "dq", OwnedRealSexp::try_from_slice(dq.as_slice())?)?;
        out.set_name_and_value(2, "dA_values", OwnedRealSexp::try_from_slice(dA.as_slice())?)?;
        out.set_name_and_value(3, "db", OwnedRealSexp::try_from_slice(db.as_slice())?)?;
        out.into()
    }

    // The number of threads in the solver's thread pool.
    fn num_threads(&self) -> savvy::Result<Sexp> {
        let v = i32::try_from(self.inner.num_threads())
            .map_err(|_| err("thread count does not fit an R integer"))?;
        v.try_into()
    }
}

// ---------------------------------------------------------------------------
// The active-set solver
// ---------------------------------------------------------------------------

fn scalar_i32(v: Sexp, name: &str) -> savvy::Result<i32> {
    let u = scalar_u32(v, name)?;
    i32::try_from(u).map_err(|_| err(format!("setting '{name}' is too large")))
}

fn as_diff_method_from_str(s: &str) -> savvy::Result<moreau_as_diff_method_t> {
    match s {
        "exact" => Ok(moreau_as_diff_method_t::MOREAU_AS_DIFF_EXACT),
        "smoothed" => Ok(moreau_as_diff_method_t::MOREAU_AS_DIFF_SMOOTHED),
        other => Err(err(format!(
            "active-set setting 'diff_method' must be \"exact\" or \"smoothed\", got \"{other}\""
        ))),
    }
}

// Build active-set settings from a named R list. A setting that is not in
// the list keeps the default of the C++ solver; a name that is not known
// here is an error.
fn build_active_set_settings(list: &ListSexp) -> savvy::Result<ActiveSetSettings> {
    let mut settings = ActiveSetSettings::default();
    let s = settings.as_raw_mut();
    for (name, value) in list.iter() {
        match name {
            "primal_tol" => s.primal_tol = scalar_f64(value, name)?,
            "dual_tol" => s.dual_tol = scalar_f64(value, name)?,
            "zero_tol" => s.zero_tol = scalar_f64(value, name)?,
            "pivot_tol" => s.pivot_tol = scalar_f64(value, name)?,
            "progress_tol" => s.progress_tol = scalar_f64(value, name)?,
            "fval_bound" => s.fval_bound = scalar_f64(value, name)?,
            "iter_limit" => s.iter_limit = scalar_i32(value, name)?,
            "time_limit" => s.time_limit = scalar_f64(value, name)?,
            "cycle_tol" => s.cycle_tol = scalar_i32(value, name)?,
            "diff_method" => s.diff_method = as_diff_method_from_str(&scalar_string(value, name)?)?,
            "diff_smoothing_mu" => s.diff_smoothing_mu = scalar_f64(value, name)?,
            "max_threads" => s.max_threads = scalar_i32(value, name)?,
            other => return Err(err(format!("unknown active-set setting '{other}'"))),
        }
    }
    Ok(settings)
}

// The default settings of the C++ active-set solver, with the names
// `build_active_set_settings` accepts. The R package compares its own
// defaults against these in a test.
#[savvy]
fn moreau_active_set_default_settings() -> savvy::Result<Sexp> {
    let settings = ActiveSetSettings::default();
    let s = settings.as_raw();
    let int = |v: i32| -> savvy::Result<OwnedIntegerSexp> {
        let mut out = OwnedIntegerSexp::new(1)?;
        out[0] = v;
        Ok(out)
    };
    let diff_method = match s.diff_method {
        moreau_as_diff_method_t::MOREAU_AS_DIFF_EXACT => "exact",
        moreau_as_diff_method_t::MOREAU_AS_DIFF_SMOOTHED => "smoothed",
    };

    let mut out = OwnedListSexp::new(12, true)?;
    out.set_name_and_value(0, "primal_tol", real1(s.primal_tol)?)?;
    out.set_name_and_value(1, "dual_tol", real1(s.dual_tol)?)?;
    out.set_name_and_value(2, "zero_tol", real1(s.zero_tol)?)?;
    out.set_name_and_value(3, "pivot_tol", real1(s.pivot_tol)?)?;
    out.set_name_and_value(4, "progress_tol", real1(s.progress_tol)?)?;
    out.set_name_and_value(5, "fval_bound", real1(s.fval_bound)?)?;
    out.set_name_and_value(6, "iter_limit", int(s.iter_limit)?)?;
    out.set_name_and_value(7, "time_limit", real1(s.time_limit)?)?;
    out.set_name_and_value(8, "cycle_tol", int(s.cycle_tol)?)?;
    out.set_name_and_value(9, "diff_method", OwnedStringSexp::try_from_scalar(diff_method)?)?;
    out.set_name_and_value(10, "diff_smoothing_mu", real1(s.diff_smoothing_mu)?)?;
    out.set_name_and_value(11, "max_threads", int(s.max_threads)?)?;
    out.into()
}

fn to_i64_vec(x: &[usize]) -> Vec<i64> {
    // A usize that came from an R integer fits an i64.
    x.iter().map(|&v| v as i64).collect()
}

// The active-set solver for quadratic programs with equality rows (zero
// cone) followed by inequality rows (nonnegative cone). It stores P and A as
// dense matrices. Its methods take the arguments of the methods of
// `MoreauSolver` and return results of the same layout, so that the R code
// treats the two alike.
#[savvy]
struct MoreauActiveSet {
    inner: ActiveSetSolver,
    n: usize,
    m: usize,
    batch_size: usize,
    nnz_P: usize,
    nnz_A: usize,
    is_setup: bool,
    has_solved: bool,
}

impl MoreauActiveSet {
    fn check_batch_size(&self, batch_size: i32) -> savvy::Result<()> {
        if to_usize(batch_size, "the batch size")? != self.batch_size {
            return Err(err(format!(
                "this solver was created for {} problems, not {batch_size}",
                self.batch_size
            )));
        }
        Ok(())
    }
}

#[savvy]
impl MoreauActiveSet {
    // Create a solver from the sparsity structure of P and A (CSR, 0-based),
    // the number of equality and inequality rows and the settings. The batch
    // size is fixed here. Matrix values come later, in `setup`.
    fn new(
        n: i32,
        m: i32,
        batch_size: i32,
        P_row_offsets: IntegerSexp,
        P_col_indices: IntegerSexp,
        A_row_offsets: IntegerSexp,
        A_col_indices: IntegerSexp,
        num_zero: i32,
        num_nonneg: i32,
        settings: ListSexp,
        enable_grad: bool,
        verbose: bool,
    ) -> savvy::Result<Self> {
        let n = to_usize(n, "the number of variables")?;
        let m = to_usize(m, "the number of constraint rows")?;
        let batch_size = to_usize(batch_size, "the batch size")?;
        if batch_size == 0 {
            return Err(err("the batch size must be at least 1"));
        }
        let num_zero = to_usize(num_zero, "the number of equality rows")?;
        let num_nonneg = to_usize(num_nonneg, "the number of inequality rows")?;
        if num_zero + num_nonneg != m {
            return Err(err(format!(
                "the cones take {} rows, but there are {m} constraint rows",
                num_zero + num_nonneg
            )));
        }

        // The C++ solver indexes its dense arrays with `int`: an m by n
        // matrix and triangular factors of side n and of side m.
        let int_max = i32::MAX as u64;
        let (n64, m64) = (n as u64, m as u64);
        if n64 * (n64 + 1) / 2 > int_max || m64 * (m64 + 1) / 2 > int_max || m64 * n64 > int_max {
            return Err(err(format!(
                "the active-set solver stores dense matrices, and a problem with {n} variables \
                 and {m} constraint rows is too large for it"
            )));
        }

        let P_ro = to_usize_vec(&P_row_offsets, "a row offset of P")?;
        let P_ci = to_usize_vec(&P_col_indices, "a column index of P")?;
        let A_ro = to_usize_vec(&A_row_offsets, "a row offset of A")?;
        let A_ci = to_usize_vec(&A_col_indices, "a column index of A")?;
        check_csr(&P_ro, &P_ci, n, n, "P")?;
        check_csr(&A_ro, &A_ci, m, n, "A")?;
        let nnz_P = P_ci.len();
        let nnz_A = A_ci.len();

        let settings = build_active_set_settings(&settings)?;

        let inner = ActiveSetSolver::new(
            n as i64,
            m as i64,
            batch_size as i64,
            &to_i64_vec(&P_ro),
            &to_i64_vec(&P_ci),
            nnz_P as i64,
            &to_i64_vec(&A_ro),
            &to_i64_vec(&A_ci),
            nnz_A as i64,
            num_zero as i64,
            num_nonneg as i64,
            &settings,
            enable_grad,
            verbose,
        )
        .map_err(err)?;

        Ok(Self {
            inner,
            n,
            m,
            batch_size,
            nnz_P,
            nnz_A,
            is_setup: false,
            has_solved: false,
        })
    }

    // Set the values of P and A (CSR order) for every problem. The value
    // vectors are flat: all of problem 1, then all of problem 2, ...
    fn setup(&mut self, P_values: RealSexp, A_values: RealSexp, batch_size: i32) -> savvy::Result<()> {
        self.check_batch_size(batch_size)?;
        if P_values.len() != self.batch_size * self.nnz_P {
            return Err(err("the values of P must have one entry per nonzero of P and problem"));
        }
        if A_values.len() != self.batch_size * self.nnz_A {
            return Err(err("the values of A must have one entry per nonzero of A and problem"));
        }
        self.inner
            .setup(P_values.as_slice(), A_values.as_slice(), false)
            .map_err(err)?;
        self.is_setup = true;
        self.has_solved = false;
        Ok(())
    }

    // Set one P and one A (CSR order) that all problems share.
    fn setup_shared(
        &mut self,
        P_values: RealSexp,
        A_values: RealSexp,
        batch_size: i32,
    ) -> savvy::Result<()> {
        self.check_batch_size(batch_size)?;
        if P_values.len() != self.nnz_P {
            return Err(err("the shared values of P must have one entry per nonzero of P"));
        }
        if A_values.len() != self.nnz_A {
            return Err(err("the shared values of A must have one entry per nonzero of A"));
        }
        self.inner
            .setup(P_values.as_slice(), A_values.as_slice(), true)
            .map_err(err)?;
        self.is_setup = true;
        self.has_solved = false;
        Ok(())
    }

    // Solve the problems that `setup` prepared, for the given q and b (flat,
    // one problem after the other). The warm start vectors are flat in the
    // same way; x, z and s come together or not at all. There are no direct
    // cones, so `warm_z_x` must be absent.
    fn solve(
        &mut self,
        q: RealSexp,
        b: RealSexp,
        warm_x: Option<RealSexp>,
        warm_z: Option<RealSexp>,
        warm_s: Option<RealSexp>,
        warm_z_x: Option<RealSexp>,
    ) -> savvy::Result<Sexp> {
        if !self.is_setup {
            return Err(err("the solver has no matrix values yet: call setup first"));
        }
        let (n, m, batch) = (self.n, self.m, self.batch_size);
        let q = q.as_slice();
        let b = b.as_slice();
        if q.len() != batch * n {
            return Err(err("q must have one entry per variable and problem"));
        }
        if b.len() != batch * m {
            return Err(err("b must have one entry per constraint row and problem"));
        }
        if warm_z_x.is_some_and(|v| v.len() > 0) {
            return Err(err("the active-set solver has no direct cones, so it takes no warm start for their duals"));
        }

        match (&warm_x, &warm_z, &warm_s) {
            (Some(x), Some(z), Some(s)) => {
                if x.len() != batch * n || z.len() != batch * m || s.len() != batch * m {
                    return Err(err("the warm start vectors do not have the lengths of x, z and s"));
                }
                self.inner
                    .solve_warm(q, b, x.as_slice(), z.as_slice(), s.as_slice())
                    .map_err(err)?;
            }
            (None, None, None) => self.inner.solve(q, b).map_err(err)?,
            _ => return Err(err("a warm start needs x, z and s together")),
        }
        self.has_solved = true;

        let mut x = Vec::with_capacity(batch * n);
        let mut z = Vec::with_capacity(batch * m);
        let mut s = Vec::with_capacity(batch * m);
        let mut status = OwnedIntegerSexp::new(batch)?;
        let mut iterations = OwnedIntegerSexp::new(batch)?;
        let mut obj_val = OwnedRealSexp::new(batch)?;
        let mut not_reported = OwnedRealSexp::new(batch)?;
        for i in 0..batch {
            let sol = self.inner.get_solution(i as i64).map_err(err)?;
            x.extend_from_slice(&sol.x);
            z.extend_from_slice(&sol.z);
            s.extend_from_slice(&sol.s);
            status[i] = sol.status;
            iterations[i] = sol.iterations;
            obj_val[i] = sol.obj_val;
            not_reported[i] = f64::na();
        }
        let solve_time = self.inner.solve_time().map_err(err)?;

        // The layout of `pack_solutions`. This solver reports one objective
        // value, which stands for the dual one too as in Moreau's Python
        // package, and no residuals. The times of construction and setup are
        // not measured here: 0 tells the R code to use its own.
        let mut out = OwnedListSexp::new(13, true)?;
        out.set_name_and_value(0, "x", OwnedRealSexp::try_from_slice(x.as_slice())?)?;
        out.set_name_and_value(1, "z", OwnedRealSexp::try_from_slice(z.as_slice())?)?;
        out.set_name_and_value(2, "s", OwnedRealSexp::try_from_slice(s.as_slice())?)?;
        out.set_name_and_value(3, "z_x", OwnedRealSexp::new(0)?)?;
        out.set_name_and_value(4, "status", status)?;
        out.set_name_and_value(5, "obj_val", OwnedRealSexp::try_from_slice(obj_val.as_slice())?)?;
        out.set_name_and_value(6, "obj_val_dual", obj_val)?;
        out.set_name_and_value(7, "iterations", iterations)?;
        out.set_name_and_value(8, "r_prim", OwnedRealSexp::try_from_slice(not_reported.as_slice())?)?;
        out.set_name_and_value(9, "r_dual", not_reported)?;
        out.set_name_and_value(10, "construction_time", real1(0.0)?)?;
        out.set_name_and_value(11, "setup_time", real1(0.0)?)?;
        out.set_name_and_value(12, "solve_time", real1(solve_time)?)?;
        out.into()
    }

    // Gradients of a loss with respect to the problem data, from its
    // gradients with respect to the solution of the last solve (flat, one
    // problem after the other). Returns the gradients with respect to the
    // values of P and A (CSR order), q and b, flat in the same way. There
    // are no direct cones, so `dz_x` must be absent.
    fn backward(
        &mut self,
        dx: RealSexp,
        dz: RealSexp,
        ds: RealSexp,
        dz_x: Option<RealSexp>,
    ) -> savvy::Result<Sexp> {
        if !self.has_solved {
            return Err(err("there is no solve to differentiate: call solve first"));
        }
        let (n, m, batch) = (self.n, self.m, self.batch_size);
        if dx.len() != batch * n {
            return Err(err("dx must have one entry per variable and problem"));
        }
        if dz.len() != batch * m || ds.len() != batch * m {
            return Err(err("dz and ds must have one entry per constraint row and problem"));
        }
        if dz_x.is_some_and(|v| v.len() > 0) {
            return Err(err("the active-set solver has no direct cones, so it takes no gradient for their duals"));
        }

        self.inner
            .backward(dx.as_slice(), dz.as_slice(), ds.as_slice())
            .map_err(err)?;

        let mut dP = Vec::with_capacity(batch * self.nnz_P);
        let mut dq = Vec::with_capacity(batch * n);
        let mut dA = Vec::with_capacity(batch * self.nnz_A);
        let mut db = Vec::with_capacity(batch * m);
        for i in 0..batch {
            let g = self.inner.get_backward(i as i64).map_err(err)?;
            dP.extend_from_slice(&g.dp_values);
            dq.extend_from_slice(&g.dq);
            dA.extend_from_slice(&g.da_values);
            db.extend_from_slice(&g.db);
        }

        let mut out = OwnedListSexp::new(4, true)?;
        out.set_name_and_value(0, "dP_values", OwnedRealSexp::try_from_slice(dP.as_slice())?)?;
        out.set_name_and_value(1, "dq", OwnedRealSexp::try_from_slice(dq.as_slice())?)?;
        out.set_name_and_value(2, "dA_values", OwnedRealSexp::try_from_slice(dA.as_slice())?)?;
        out.set_name_and_value(3, "db", OwnedRealSexp::try_from_slice(db.as_slice())?)?;
        out.into()
    }

    // The number of threads a solve or a backward pass of the batch runs on.
    fn num_threads(&self) -> savvy::Result<Sexp> {
        self.inner.num_threads().map_err(err)?.try_into()
    }
}
