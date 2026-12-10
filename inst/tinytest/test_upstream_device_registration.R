## Port of Moreau's packages/moreau/tests/python/test_device_registration.py
## (tag v0.5.0, Apache License 2.0): the one test of that file that this
## package has a counterpart for, with the same assertion.
##
## Not ported:
## - TestDeviceDiscovery::test_available_devices_sorted_by_priority,
##   test_default_device_is_highest_priority and
##   test_device_error_returns_none_for_available, and the classes
##   TestDeviceRegistration (3 tests), TestGetDeviceComponent (3 tests),
##   TestTorchAvailable (3 tests) and TestResetRegistry (1 test): the
##   registry of devices of the Python package, where a backend registers
##   itself with a priority. This package has one device and no registry.
## - TestDeviceDiscovery::test_device_available_cpu_always_true and
##   test_device_available_unregistered_false: this package has no
##   counterpart of device_available(); moreau_available_devices() lists the
##   devices.
## - TestCudaRegistration (3 tests): CUDA only.

## @moreau test_device_registration.py::TestDeviceDiscovery::test_available_devices_includes_cpu
expect_true("cpu" %in% moreau_available_devices())
