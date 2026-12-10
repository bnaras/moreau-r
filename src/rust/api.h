SEXP savvy_moreau_active_set_default_settings__ffi(void);
SEXP savvy_moreau_clock__ffi(void);
SEXP savvy_moreau_rust_default_settings__ffi(void);

// methods and associated functions for MoreauActiveSet
SEXP savvy_MoreauActiveSet_backward__ffi(SEXP self__, SEXP c_arg__dx, SEXP c_arg__dz, SEXP c_arg__ds, SEXP c_arg__dz_x);
SEXP savvy_MoreauActiveSet_new__ffi(SEXP c_arg__n, SEXP c_arg__m, SEXP c_arg__batch_size, SEXP c_arg__P_row_offsets, SEXP c_arg__P_col_indices, SEXP c_arg__A_row_offsets, SEXP c_arg__A_col_indices, SEXP c_arg__num_zero, SEXP c_arg__num_nonneg, SEXP c_arg__settings, SEXP c_arg__enable_grad, SEXP c_arg__verbose);
SEXP savvy_MoreauActiveSet_num_threads__ffi(SEXP self__);
SEXP savvy_MoreauActiveSet_setup__ffi(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size);
SEXP savvy_MoreauActiveSet_setup_shared__ffi(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size);
SEXP savvy_MoreauActiveSet_solve__ffi(SEXP self__, SEXP c_arg__q, SEXP c_arg__b, SEXP c_arg__warm_x, SEXP c_arg__warm_z, SEXP c_arg__warm_s, SEXP c_arg__warm_z_x);

// methods and associated functions for MoreauSolver
SEXP savvy_MoreauSolver_backward__ffi(SEXP self__, SEXP c_arg__dx, SEXP c_arg__dz, SEXP c_arg__ds, SEXP c_arg__dz_x);
SEXP savvy_MoreauSolver_new__ffi(SEXP c_arg__n, SEXP c_arg__m, SEXP c_arg__P_row_offsets, SEXP c_arg__P_col_indices, SEXP c_arg__A_row_offsets, SEXP c_arg__A_col_indices, SEXP c_arg__cone_types, SEXP c_arg__cone_dims, SEXP c_arg__cone_nalpha, SEXP c_arg__cone_alphas, SEXP c_arg__dir_types, SEXP c_arg__dir_nidx, SEXP c_arg__dir_dims, SEXP c_arg__dir_nalpha, SEXP c_arg__dir_indices, SEXP c_arg__dir_alphas, SEXP c_arg__settings, SEXP c_arg__ipm_settings, SEXP c_arg__num_threads, SEXP c_arg__enable_grad, SEXP c_arg__b_sparsity_pattern);
SEXP savvy_MoreauSolver_num_threads__ffi(SEXP self__);
SEXP savvy_MoreauSolver_setup__ffi(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size);
SEXP savvy_MoreauSolver_setup_shared__ffi(SEXP self__, SEXP c_arg__P_values, SEXP c_arg__A_values, SEXP c_arg__batch_size);
SEXP savvy_MoreauSolver_solve__ffi(SEXP self__, SEXP c_arg__q, SEXP c_arg__b, SEXP c_arg__warm_x, SEXP c_arg__warm_z, SEXP c_arg__warm_s, SEXP c_arg__warm_z_x);
