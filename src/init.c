
// clang-format sorts includes unless SortIncludes: Never. However, the ordering
// does matter here. So, we need to disable clang-format for safety.

// clang-format off
#include <stdint.h>
#include <Rinternals.h>
#include <R_ext/Parse.h>
// clang-format on

#include "rust/api.h"

static uintptr_t TAGGED_POINTER_MASK = (uintptr_t)1;

SEXP handle_result(SEXP res_) {
    uintptr_t res = (uintptr_t)res_;

    // An error is indicated by tag.
    if ((res & TAGGED_POINTER_MASK) == 1) {
        // Remove tag
        SEXP res_aligned = (SEXP)(res & ~TAGGED_POINTER_MASK);

        // Currently, there are two types of error cases:
        //
        //   1. Error from Rust code
        //   2. Error from R's C API, which is caught by R_UnwindProtect()
        //
        if (TYPEOF(res_aligned) == CHARSXP) {
            // In case 1, the result is an error message that can be passed to
            // Rf_errorcall() directly.
            Rf_errorcall(R_NilValue, "%s", CHAR(res_aligned));
        } else {
            // In case 2, the result is the token to restart the
            // cleanup process on R's side.
            R_ContinueUnwind(res_aligned);
        }
    }

    return (SEXP)res;
}

SEXP savvy_moreau_active_set_default_settings__impl(void) {
    SEXP res = savvy_moreau_active_set_default_settings__ffi();
    return handle_result(res);
}

SEXP savvy_moreau_clock__impl(void) {
    SEXP res = savvy_moreau_clock__ffi();
    return handle_result(res);
}

SEXP savvy_moreau_rust_default_settings__impl(void) {
    SEXP res = savvy_moreau_rust_default_settings__ffi();
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_backward__impl(SEXP self__, SEXP c_arg__dx, SEXP c_arg__dz, SEXP c_arg__ds, SEXP c_arg__dz_x) {
    SEXP res = savvy_MoreauActiveSet_backward__ffi(self__, c_arg__dx, c_arg__dz, c_arg__ds, c_arg__dz_x);
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_new__impl(SEXP c_arg__n, SEXP c_arg__m, SEXP c_arg__batch_size, SEXP c_arg__P_row_offsets, SEXP c_arg__P_col_indices, SEXP c_arg__A_row_offsets, SEXP c_arg__A_col_indices, SEXP c_arg__num_zero, SEXP c_arg__num_nonneg, SEXP c_arg__settings, SEXP c_arg__enable_grad, SEXP c_arg__verbose) {
    SEXP res = savvy_MoreauActiveSet_new__ffi(c_arg__n, c_arg__m, c_arg__batch_size, c_arg__P_row_offsets, c_arg__P_col_indices, c_arg__A_row_offsets, c_arg__A_col_indices, c_arg__num_zero, c_arg__num_nonneg, c_arg__settings, c_arg__enable_grad, c_arg__verbose);
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_num_threads__impl(SEXP self__) {
    SEXP res = savvy_MoreauActiveSet_num_threads__ffi(self__);
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_setup__impl(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size) {
    SEXP res = savvy_MoreauActiveSet_setup__ffi(self__, c_arg__P_values, c_arg__A_values, c_arg__batch_size);
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_setup_shared__impl(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size) {
    SEXP res = savvy_MoreauActiveSet_setup_shared__ffi(self__, c_arg__P_values, c_arg__A_values, c_arg__batch_size);
    return handle_result(res);
}

SEXP savvy_MoreauActiveSet_solve__impl(SEXP self__, SEXP c_arg__q, SEXP c_arg__b, SEXP c_arg__warm_x, SEXP c_arg__warm_z, SEXP c_arg__warm_s, SEXP c_arg__warm_z_x) {
    SEXP res = savvy_MoreauActiveSet_solve__ffi(self__, c_arg__q, c_arg__b, c_arg__warm_x, c_arg__warm_z, c_arg__warm_s, c_arg__warm_z_x);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_backward__impl(SEXP self__, SEXP c_arg__dx, SEXP c_arg__dz, SEXP c_arg__ds, SEXP c_arg__dz_x) {
    SEXP res = savvy_MoreauSolver_backward__ffi(self__, c_arg__dx, c_arg__dz, c_arg__ds, c_arg__dz_x);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_new__impl(SEXP c_arg__n, SEXP c_arg__m, SEXP c_arg__P_row_offsets, SEXP c_arg__P_col_indices, SEXP c_arg__A_row_offsets, SEXP c_arg__A_col_indices, SEXP c_arg__cone_types, SEXP c_arg__cone_dims, SEXP c_arg__cone_nalpha, SEXP c_arg__cone_alphas, SEXP c_arg__dir_types, SEXP c_arg__dir_nidx, SEXP c_arg__dir_dims, SEXP c_arg__dir_nalpha, SEXP c_arg__dir_indices, SEXP c_arg__dir_alphas, SEXP c_arg__settings, SEXP c_arg__ipm_settings, SEXP c_arg__num_threads, SEXP c_arg__enable_grad, SEXP c_arg__b_sparsity_pattern) {
    SEXP res = savvy_MoreauSolver_new__ffi(c_arg__n, c_arg__m, c_arg__P_row_offsets, c_arg__P_col_indices, c_arg__A_row_offsets, c_arg__A_col_indices, c_arg__cone_types, c_arg__cone_dims, c_arg__cone_nalpha, c_arg__cone_alphas, c_arg__dir_types, c_arg__dir_nidx, c_arg__dir_dims, c_arg__dir_nalpha, c_arg__dir_indices, c_arg__dir_alphas, c_arg__settings, c_arg__ipm_settings, c_arg__num_threads, c_arg__enable_grad, c_arg__b_sparsity_pattern);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_num_threads__impl(SEXP self__) {
    SEXP res = savvy_MoreauSolver_num_threads__ffi(self__);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_setup__impl(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size) {
    SEXP res = savvy_MoreauSolver_setup__ffi(self__, c_arg__P_values, c_arg__A_values, c_arg__batch_size);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_setup_shared__impl(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size) {
    SEXP res = savvy_MoreauSolver_setup_shared__ffi(self__, c_arg__P_values, c_arg__A_values, c_arg__batch_size);
    return handle_result(res);
}

SEXP savvy_MoreauSolver_solve__impl(SEXP self__, SEXP c_arg__q, SEXP c_arg__b, SEXP c_arg__warm_x, SEXP c_arg__warm_z, SEXP c_arg__warm_s, SEXP c_arg__warm_z_x) {
    SEXP res = savvy_MoreauSolver_solve__ffi(self__, c_arg__q, c_arg__b, c_arg__warm_x, c_arg__warm_z, c_arg__warm_s, c_arg__warm_z_x);
    return handle_result(res);
}


static const R_CallMethodDef CallEntries[] = {
    {"savvy_moreau_active_set_default_settings__impl", (DL_FUNC) &savvy_moreau_active_set_default_settings__impl, 0},
    {"savvy_moreau_clock__impl", (DL_FUNC) &savvy_moreau_clock__impl, 0},
    {"savvy_moreau_rust_default_settings__impl", (DL_FUNC) &savvy_moreau_rust_default_settings__impl, 0},
    {"savvy_MoreauActiveSet_backward__impl", (DL_FUNC) &savvy_MoreauActiveSet_backward__impl, 5},
    {"savvy_MoreauActiveSet_new__impl", (DL_FUNC) &savvy_MoreauActiveSet_new__impl, 12},
    {"savvy_MoreauActiveSet_num_threads__impl", (DL_FUNC) &savvy_MoreauActiveSet_num_threads__impl, 1},
    {"savvy_MoreauActiveSet_setup__impl", (DL_FUNC) &savvy_MoreauActiveSet_setup__impl, 4},
    {"savvy_MoreauActiveSet_setup_shared__impl", (DL_FUNC) &savvy_MoreauActiveSet_setup_shared__impl, 4},
    {"savvy_MoreauActiveSet_solve__impl", (DL_FUNC) &savvy_MoreauActiveSet_solve__impl, 7},
    {"savvy_MoreauSolver_backward__impl", (DL_FUNC) &savvy_MoreauSolver_backward__impl, 5},
    {"savvy_MoreauSolver_new__impl", (DL_FUNC) &savvy_MoreauSolver_new__impl, 21},
    {"savvy_MoreauSolver_num_threads__impl", (DL_FUNC) &savvy_MoreauSolver_num_threads__impl, 1},
    {"savvy_MoreauSolver_setup__impl", (DL_FUNC) &savvy_MoreauSolver_setup__impl, 4},
    {"savvy_MoreauSolver_setup_shared__impl", (DL_FUNC) &savvy_MoreauSolver_setup_shared__impl, 4},
    {"savvy_MoreauSolver_solve__impl", (DL_FUNC) &savvy_MoreauSolver_solve__impl, 7},
    {NULL, NULL, 0}
};

void R_init_moreau(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);

    // Functions for initialization, if any.

}
