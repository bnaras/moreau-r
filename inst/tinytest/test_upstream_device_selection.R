## Port of Moreau's packages/moreau/tests/python/test_device_selection.py (tag
## v0.5.0, Apache License 2.0): the same assertions.
##
## Not ported:
## - TestDeviceAPI::test_device_available_cpu,
##   TestDeviceAPI::test_device_available_nonexistent,
##   TestDeviceAPI::test_default_device, TestDeviceAPI::test_set_default_device
##   and TestDeviceAPI::test_set_default_device_invalid: this package has
##   moreau_available_devices() only; it has no counterpart of
##   device_available(), default_device(), get_default_device() and
##   set_default_device().
## - the two tests of TestTorchSolverWithDevice, which test the torch
##   interface.

source("upstream_helpers.R", local = TRUE)

## @moreau test_device_selection.py::TestDeviceAPI::test_available_devices
devices <- moreau_available_devices()
expect_true(is.character(devices))
expect_true("cpu" %in% devices)
