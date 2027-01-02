[![Codecov](https://codecov.io/github/chem-william/tng-rs/coverage.svg?branch=main)](https://codecov.io/gh/chem-william/tng-rs)
[![dependency status](https://deps.rs/repo/github/chem-william/tng-rs/status.svg)](https://deps.rs/repo/github/chem-william/tng-rs)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19699812.svg)](https://doi.org/10.5281/zenodo.19699812)

# tng-rs

A Rust port of the Trajectory Next Generation (TNG) library. The original library was made by the GROMACS team and can be found [here](https://gitlab.com/gromacs/tng)

The port matches the behavior at commit `f8d55273` at [https://gitlab.com/gromacs/tng](https://gitlab.com/gromacs/tng).

## Development
You can run the tests with debug output in the following way:
```bash
RUST_LOG=debug cargo test -- --nocapture
```

## Testing
There is internal unit testing to make sure that the Rust code works (and keeps working), there's FFI tests to compare with the C lib where the C code acts as the ground-truth (bugs and all),
and there's some property-based testing using [`proptest`](https://docs.rs/proptest/latest/proptest/) where either the Rust code is expected to be internally consistent or the C code is used as a ground-truth.

## Differences from the C lib
There are some patterns that are quite difficult to port where I decided to change the public API slightly. One being the fact that the original C lib makes use of circular references to have a molecule point to its parent residue while the parent residue points to that molecule. [It's not impossible to have in Rust](https://rust-classes.com/chapter_advanced_cicular_references), just a bit more cumbersome than in C.
Due to this, in some places the takes/returns an index to the residue, chain, molecules, etc. instead of the entity itself.

Searches over molecule-owned collections are exposed on `Molecule` in Rust. In practice, `chain_find` and `atom_find` correspond to C's `tng_molecule_chain_find` and `tng_molecule_atom_find`, while `residue_find` is a Rust convenience.

## Citation
Consider citing original paper developing the TNG format -- ["An efficient and extensible format, library, and API for binary trajectory data from molecular simulations"](https://doi.org/10.1002/jcc.23495) -- if you find this lib useful.

## LLM usage
Parts of the code has been translated with the use of large language models (LLMs). All code has been reviewed by humans.

## Bug fixes compared to the C lib
These commits fix bugs in the original C library, so the behavior differs from it on purpose:

- [`96ab3d5`](https://github.com/chem-william/tng-rs/commit/96ab3d54d977cc4af6412a30cb242ed1185c7f06): `util_trajectory_next_frame_present_data_blocks_find` remembers the frame it found, so repeated calls move forward even if the data is not read in between. C only updates this when the data is read.
- [`f15c77d`](https://github.com/chem-william/tng-rs/commit/f15c77d4413f664b798316048af084b66f555009): Range reads apply the particle mapping in every frame set. C does not load the mapping for the first frame set of a range, so those particles are returned in their local order.
- [`cf13f9c`](https://github.com/chem-william/tng-rs/commit/cf13f9ccacc6aa68a1068217c2b3c6bc61d12683): Reading a block whose particle mapping points past the frame set's particle count widens the output to fit. C writes outside its buffer.
- [`2edd161`](https://github.com/chem-william/tng-rs/commit/2edd161a930c1fcc81d25c6c3217cc4b446971a6): Frame set pointers are always written in the byte order of the file. C swaps the same value again before each write, so every second pointer ends up in the wrong byte order when the file and the host differ.
- [`827e687`](https://github.com/chem-william/tng-rs/commit/827e68763b027f0137bac3aaa7d56969a66d982f): `data_get_stride_length` returns the stride length of non-particle data, such as the box shape. C leaves the output unset.
- [`15506a1`](https://github.com/chem-william/tng-rs/commit/15506a1c7c853b4cc4331c499bac81ccbd12a068): The lookups by particle number, such as `atom_name_of_particle_nr_get`, take the preceding molecule types into account. C can return the wrong atom, residue or chain when there is more than one molecule type.
