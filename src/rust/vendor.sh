#!/bin/sh -e

## Vendors the Rust crates that this package is built from into vendor.tar.xz
## and writes the cargo configuration that points the build at them
## (cargo_vendor_config.toml). Run it in src/rust whenever Cargo.toml or
## Cargo.lock changes:
##
##   sh vendor.sh
##
## and then, in the package root, `Rscript update_authors.R`, which reads the
## archive written here.
##
## Adapted from the script by Hiroaki Yutani in the string2path package, as
## used in the clarabel package. Needs GNU tar as `gtar`, and `xz`.

rm -Rf vendor

## cargo prints the source replacement configuration on standard output. The
## build puts it in src/.cargo, so the directory is relative to src.
cargo vendor --locked --versioned-dirs vendor |
  sed -e 's|^directory = "vendor"$|directory = "rust/vendor"|' > cargo_vendor_config.toml

## Files that no build of this package reads are left out, to keep the source
## package small:
##   - lapack-sys carries the Fortran source of LAPACK (70 MB); the package
##     takes LAPACK from R.
##   - moreau-cpu carries its tests, examples, Python packaging and the C++
##     active-set solver; this package compiles its own copy of the latter
##     (src/active_set).
## cargo verifies the files of a vendored crate against the list in its
## .cargo-checksum.json, so that list is emptied for the two crates.
prune() {
  crate="$1"
  shift
  for d in "$@"; do
    rm -Rf "vendor/${crate}/${d}"
  done
  sed -e 's/"files":{[^}]*}/"files":{}/' "vendor/${crate}/.cargo-checksum.json" > checksum.tmp
  mv checksum.tmp "vendor/${crate}/.cargo-checksum.json"
}

for crate in vendor/lapack-sys-*; do
  prune "$(basename "${crate}")" lapack
done
for crate in vendor/moreau-cpu-*; do
  prune "$(basename "${crate}")" tests examples python cpp scripts
done

## A reproducible archive, c.f. https://reproducible-builds.org/docs/archives/
echo
echo "Tarring up files"
XZ_OPT=-9e gtar \
  --sort=name \
  --mtime='1970-01-01 00:00:00Z' \
  --owner=0 \
  --group=0 \
  --numeric-owner \
  --xz \
  --create \
  --file=vendor.tar.xz \
  vendor

rm -Rf vendor

ls -l vendor.tar.xz
echo
echo "Wrote vendor.tar.xz and cargo_vendor_config.toml."
echo "Now run, in the package root: Rscript update_authors.R"
