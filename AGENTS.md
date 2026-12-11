# Working with flucs

`flucs` is a GPU-native framework for evolving systems of partial differential
equations. This repository contains shared infrastructure and numerical solvers;
physical systems are separately installed plugins. System repositories are in
the [flucs-code organisation](https://github.com/flucs-code).

## Start here

Before working, read applicable repository instructions, inspect the branch,
`git status --short`, and relevant diffs, and preserve existing user changes.
Locate the core checkout and the selected system's checkout or installed source;
do not assume sibling directories, matching branches, or a particular machine.
Confirm which Python environment, solver, system, and input are being used.
`flucs --list` shows installed solver and system entry points.

Use this guide for orientation, then read the current implementation and its
callers. Read the selected solver guide from the inventory below before working
on a system; follow other source links selectively.

| Task | Start with |
| --- | --- |
| Run an existing system | Scientific references, installation/run workflow, configuration |
| Implement equations | Architecture, selected solver guide, new-system workflow |
| Add forcing or diagnostics | Selected solver guide, system implementation, diagnostics/output |
| Analyse saved results | Output/restart conventions and postprocessing |
| Test a physical system | Regression/statistical tests and shared testing tools |
| Develop core infrastructure | Core testing and change discipline |

## Architecture and extension philosophy

**Implement physical equations in system plugins. Almost every new problem
should use the existing solver without changing it.** Solvers provide numerical
methods; systems supply equations and physical choices. Express new terms,
forcing, constraints, and auxiliary calculations through the solver's system
interfaces and optional hooks. Consult its guide for domain assumptions and
available extension points before proposing a shared numerical change.

| Component | Responsibility | Main source |
| --- | --- | --- |
| CLI and discovery | Installed plugins, run modes, logging entry point | [flucs.py](src/flucs/flucs.py) |
| Input | Defaults, TOML, overrides, object construction | [input.py](src/flucs/input.py) |
| Generic system | Precision, compilation, diagnostics/output lifecycle | [flucs_system.py](src/flucs/systems/flucs_system.py) |
| Generic solver/timestepper | Abstract numerical interfaces and stopping | [flucs_solver.py](src/flucs/solvers/flucs_solver.py) |
| Physical system | Equations, physical parameters, model kernels and diagnostics | External plugin |
| Diagnostics and output | Variables, caches, scheduling, serialization | [diagnostic.py](src/flucs/diagnostic.py), [output.py](src/flucs/output.py) |
| Restart and analysis | Saved state and postprocessing | [restart.py](src/flucs/restart.py), [postprocessing.py](src/flucs/postprocessing.py) |
| Testing | Isolated construction and reusable pytest integration | [testing](src/flucs/testing) |

Python entry points connect installed packages:

- `flucs.solvers` registers solver classes.
- `flucs.systems` registers physical system classes from plugins.
- `flucs.output` registers output implementations, currently `text` and `netcdf4`.

See [pyproject.toml](pyproject.toml) for registration, dependencies, and tools.
A system plugin is installed separately into the same environment as core.
`FlucsInput` constructs and links the chosen system and solver; the solver
constructs its selected timestepper. Registering an output implementation is
separate from defining a physical diagnostic.

## Solver guide inventory

**Before running, implementing, testing, or modifying a system, read the guide
for its selected solver.** This applies in external plugin repositories as well
as core. Use `setup.solver` in the input, the system's base class, and installed entry points
to identify the relevant guide. Supporting Markdown guides are not automatically
loaded as agent instructions; read the linked file explicitly.

| Solver | System base | Guide |
| --- | --- | --- |
| `FourierSolver` | `FourierSystem` | [Fourier system guide](src/flucs/solvers/fourier/fourier_system.md) |

Keep solver-specific conventions, hooks, examples, and numerical tests beside
the implementation. When modifying a solver or its system interfaces, update the
relevant solver guide in the same change so it reflects the implementation.
When adding a solver, add its guide and inventory entry; keep this root guide
focused on shared framework behaviour.

## Scientific references

Before running, interpreting, or changing a physical model, read the papers
cited by its repository, source docstrings, or maintained inputs. Establish the
equations, normalisation, field definitions, parameter meanings, and physical
limits. For the currently documented systems, also consult the
[flucs paper](https://arxiv.org/abs/2610.40794v1). Use the paper for the mathematical
model and the current source for implemented options and numerical conventions.
Check for differences rather than assuming either describes every runtime case.

## Install and run an existing system

Follow [README.md](README.md) for installation details. For editable development,
create an environment and install core plus the chosen plugin into it. From
the core checkout, for example:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda13]'
python -m pip install -e /path/to/system-repository
flucs --list
```

Use `cuda12` instead for a CUDA 12 toolkit. The CUDA 12/13 extras include both
CuPy and the nvmath dependency used by the Fourier implementation. The current
`cuda11` extra installs only CuPy and is not a complete Fourier installation;
do not treat it as an interchangeable fallback. Selecting the CuPy FFT wrapper
does not bypass the nvmath import. GPU execution requires working dependencies
and CUDA, not merely a successful package installation.
Install developer dependencies when working on code/tests; see the README's
`dev` dependency group and `uv` alternative.

Prefer a maintained input from the system repository or generate defaults in a
new run directory. Replace `SystemName` with an installed system entry point:

```bash
mkdir -p /path/to/new-run
flucs --io_path /path/to/new-run --init SystemName
```

Read the selected solver guide and inspect `input.toml` before running. Defaults
are a starting point, not a validated physical experiment. Configure box lengths, resolution, physical
parameters, initial conditions, duration, timestep/CFL controls, forcing,
diagnostics, and restart behaviour using the model's references.

```bash
flucs --io_path /path/to/new-run
flucs --io_path /path/to/new-run --override time.dt_max 0.001
```

Normal execution defaults to run mode; `--run` is also explicit. Overrides use
alternating dotted keys and values. Input and outputs share the input directory;
normal runs write `output.log`. Inspect the reported final time, timestep,
stability information, health checks, diagnostics, and restart rather than assuming exit alone proves
scientific correctness. Use separate directories for separate experiments.

`flucs -t N` requests a timing run; consult the solver guide for its behaviour.
The current CLI invokes Nsight Systems for this mode, so its profiling tools must be available. Use
`flucs --help` for other modes. `--clean` removes output/restart files: use it
only when discarding those run products is intended.

## Configuration, lifecycle, and shared services

Defaults live in TOML files alongside system classes with matching module stems.
They are loaded through the class hierarchy: generic system, solver-specific
system base, then physical system. User TOML is applied over defaults, followed
by command-line overrides. Dotted access such as `input['time.dt_max']` reads the
resolved configuration. Inherit shared solver defaults and use the system TOML
for model defaults. Set case-specific resolution, diagnostic selections, and
output cadence in the run input.

Solver/system classes are selected from the input file during construction;
command-line overrides are not a general mechanism to replace those types.
Resolved input becomes read-only after initialisation. Conversion uses default
value types. During setup, validate user-supplied ranges, finiteness, dimensions,
and cross-parameter constraints as required by the model. Check conversion
before relying on a guard to reject the original input value.

`FlucsInput` constructs and links the system/solver. Construction interprets
input but does not itself execute a simulation. The solver's `run()` controls
setup, compilation, initialisation, evolution, and finalisation; see its guide
for the exact order, state resets, and timestep hooks. Do not assume a particular
solver's sequencing is a requirement of the generic base classes.

Keep parent calls at the appropriate point in overrides. Allocate before using
arrays and bind kernels before launching them. Review reset/history semantics
before reusing an object for another run.

Core provides precision types, module definitions, `KernelWrapper` and kernel
collections, temporary arrays, logging through `flucsprint`/`FlucsLogHandler`,
diagnostic scheduling/caches, output writers, restart management, and common
analysis/testing tools. Reuse these rather than introducing parallel machinery.
Kernel/module utilities are in [utilities/cupy.py](src/flucs/utilities/cupy.py).

## Variable names, comments, and code organisation

Before writing a system, open the corresponding maintained Python, CUDA, TOML,
diagnostic, and postprocessing files for the pieces you are implementing. Use
KREHM as the primary example for Fourier systems and use the solver guide to
find the relevant files. Use their method order, section structure, and naming
as a starting point. Adapt the parts that differ because of the model or solver
contract.

### Variable names

- Use descriptive names for implementation details, data collections,
  intermediate calculations, and control flags. Prefer names such as
  `spectral_indices` and `time_derivative_scales`. Carry established lifecycle
  names such as `current_dt`, `current_time`, `current_step`, and `fields` through
  model code and diagnostics.
- Retain established mathematical notation where it makes equations easier
  to follow: `phi`, `apar`, `T`, `kx`, `ky`, `kz`, `dt`, and `dWdt` are
  appropriate. Short loop indices are appropriate in small mathematical
  loops. Explain unfamiliar symbols or abbreviations when introducing them.
- Include distinctions that matter to correctness: current versus previous
  fields, actual versus reference data, real versus Fourier space, or
  individual contributions versus totals.
- In CUDA, follow nearby storage conventions, including `_global` for
  global-memory arrays and descriptive names for values loaded locally.
  Preserve established `real_`, `dft_`, index, and field naming conventions.
- Give nontrivial intermediate expressions meaningful names, such as
  `phi_contribution` or `gamma_factor`. Avoid generic names such as `tmp`
  or `data` outside a small scope where their meaning is unambiguous.
- Keep terminology consistent between Python, CUDA, configuration, and
  diagnostics. Preserve required interface names and established physical
  notation; avoid unrelated renaming when making a focused change.

### Comments and documentation

- Divide calculations into logical blocks separated by blank lines.
  Reuse the reference file's short comments for equivalent operations, such as
  `Get fields` or `Check if we are within bounds`. Use a short physical comment
  where the calculation differs.
- State the equation in the system class docstring. Use compact mathematical
  notation beside the relevant code to explain physical definitions, signs,
  normalisations, and non-obvious factors.
- Document array layout, field ordering, padded modes, memory aliasing, and
  synchronisation beside the code that depends on them. List fixed buffer
  slots at their allocation or kernel registration.
- Put opening and closing triple quotes on their own lines. Document
  non-obvious inputs, outputs, shapes, and side effects. Use the existing
  Parameters/Returns style where a fuller interface description is useful.
- Update comments and docstrings when changing the implementation.

### Section separators

- Preserve the file's existing separator style and hierarchy. Core Python
  commonly uses hash banners for major sections and dashed comment banners
  for subsections; CUDA commonly uses slash banners around section titles.
- Use separators to group substantial areas such as configuration, solver
  functions, model helpers, forcing, and diagnostics. Use short block
  comments within functions.
- Copy the surrounding width and indentation. Do not introduce a new banner
  style or add large separators around every small operation.

## Implement a physical system plugin

1. Establish the equations, normalisation, fields, parameters, and physical
   constraints from the scientific references.
2. Select a solver and read its guide. Use its recommended implementation and
   base class. Keep physical terms in the system plugin.
3. Follow the packaging layout of a maintained plugin and register the class in
   `flucs.systems`. Verify that the built wheel includes the matching CUDA and
   default TOML files. Add package-data configuration only if the existing build
   setup needs it to ship those resources.
4. Implement the equations, initialisation, and required hooks using the solver
   contract. Preserve parent lifecycle work. Document the shape, dtype, ordering,
   and mutability expected by helpers and rely on the established contracts for
   solver-owned arrays in hot paths.
5. Add physical diagnostics, forcing, and postprocessing as required.
6. Install and verify discovery. Use the shared infrastructure below for
   regression and statistical tests when they are in scope.

A plugin's `pyproject.toml` registration has this form:

```toml
[project.entry-points."flucs.systems"]
MySystem = "my_plugin.my_system:MySystem"
```

The solver guide supplies the class layout, signatures, and numerical
conventions. For example, in a Fourier system keep the CPU reference arrays in
the solver's native component order. Spell out small, fixed loads or stores
where they make packed buffers, physical directions, or aliasing easier to
follow. Use reusable helpers for repeated mathematical operations such as a
curl or projection.

## Diagnostics, output, restarts, and analysis

### Diagnostics and output

Systems register diagnostic classes in `diags`; inherited diagnostics are
available through the class hierarchy. Subclass `FlucsDiagnostic`, declare
variables/dimensions with `FlucsDiagnosticVariable`, and declare configurable
options in `option_defaults`. Follow a maintained diagnostic for registration,
calculation, caching, and any required CUDA functors.

Reuse the solver's common diagnostics and call its reduction API directly so
the functor, input arguments, and output type are visible. Check the weighting,
domain, and normalisation. Use `self.system` directly. For scalar budgets,
calculate and save each physical term in the same block. Save an exact zero for
an inactive term in the declared budget and leave a measured derivative
undefined when there is no previous sample. Skip expensive work for disabled
terms. Keep scalar, spectral, and flux definitions consistent, and preserve
evolved state during diagnostic transformations.

Each `output.<name>` selects a writer, diagnostics, and `save_steps`. Sampling
caches diagnostic data; `output.write_steps` controls disk writes. Frequent
sampling of large arrays can consume substantial CPU memory before a write.
Negative output `save_steps` disables that output. Final writes are forced.

Files are `output.<name>.txt` or `output.<name>.nc`. Text output includes timing/
state columns before scalar diagnostics; inspect its header. NetCDF has numbered
run groups containing time, `dt`, resolved `input_file`, and diagnostic subgroups.
Complex quantities are split into `_real`/`_imag`. Time is `f8` even when fields
are single precision. Coordinates and diagnostic dimensions are part of the
schema; inspect the actual groups rather than guessing variable paths.

### Restarts

Restart files contain time, timestep, system state, and resolved input metadata.
`get_restart_data()` must expose solver state, not display-transformed fields.
The system prepares loaded state through its restart hooks; consult its solver
guide for remapping and state semantics. Preserve metadata consumed by those hooks.

Use either `restart.restart_if_exists` or `restart.restart_from`, not both.
Relative restart paths are resolved against the run directory. Loading restores
the saved timestep as the initial timestep, even if `time.dt_max` differs.
`restart.reset_time` chooses zero or saved starting time; `time.tfinal` specifies
the additional interval from that starting time. Check matched final physical
times when comparing a restarted and reference run.

Review which model/solver auxiliary state is saved. A restart of evolved fields
need not reproduce a stochastic realisation; consult the selected solver guide
before promising deterministic continuation.

### Postprocessing

```bash
flucs --io_path /path/to/run --postprocess
flucs --io_path /path/to/run --postprocess <script-number> --help
```

Discovery combines generic, solver, and system scripts; select from the current
listing rather than hard-coding indices. Arguments after `--postprocess` go to
the script. Helpers named `_*.py` are excluded from script discovery.

Start an analogous plot from the corresponding maintained script. Keep its
parser structure, explicit data loads and plotting calls, axis settings, and
save flow. Change the keys, labels, normalisation, and budget terms required by
the model, along with any requested plotting changes. Keep scripts standalone
using `FlucsPostProcessing` for parser construction, file discovery, NetCDF
loading, complex reconstruction, and saving. A small argument-to-key mapping
can serve several diagnostics with the same plot.

Preserve the restart boundaries returned by the loaders when differencing or
averaging, and inspect input changes across groups. Do not integrate across
gaps or restart discontinuities. `post.save()` only saves when a save destination
is supplied. Use physical normalisations consistent with the saved diagnostics.

Use `post.avg(values, coordinate, ...)` and `post.std(values, coordinate, ...)`
for coordinate-weighted statistics of unevenly sampled outputs. Both accept
`axis`, loader `boundaries`, and `ignore_nan=False`. With `ignore_nan=True`,
intervals with a missing endpoint contribute neither integral nor duration.
Pass adjusted boundary indices when selecting a subset of samples. These
helpers do not interpolate window edges or validate cross-group input changes.

## System tests: regression and statistics

**Build physical-system testing around regression and statistical runtime tests,
as in the maintained system repositories.** These provide complementary evidence;
additional focused equation checks can supplement them where useful. Keep tests
readable, each with a clear physical or numerical claim.

A repository may contain several systems:

```text
tests/
  conftest.py
  <system_name>/
    regression/
      test_<system_name>_regression.py
      <case_name>/
        single/  # input, initial/final restarts, outputs, authentic log
        double/  # corresponding double-precision reference run
    statistics/
      test_<system_name>_statistics.py
      <case_name>/
        input.toml # plus reference outputs, log, and restart when produced
```

Name reference directories after the physical case using lowercase
`snake_case`, with a paper/year prefix where it identifies a published setup.
Use the same case name under regression and statistics for the same setup;
precision belongs below the regression case. Add another case directory when
adding a distinct reference run. Several tests may share one case, so the folder
need not match a test function name. Keep test modules outside reference folders.

Resolve references explicitly from the test module, for example:

```python
reference_dir = pl.Path(__file__).parent / "case_name" / precision
```

Each case contains its complete reference run; actual test output goes to an
isolated directory such as `tmp_path`. See the selected solver guide for current
case names and examples.

### Short evolution regression

Run a short matched evolution, commonly from a developed saved restart, in
single and double precision. Compare final fields and relevant diagnostic
histories at matching times, including appropriate timestep/CFL information.
This detects changes to the maintained evolution; it is not independent proof
that the published equations were implemented correctly.

Choose duration and fixed timestep from the model's evolution and runtime cost,
limiting chaotic divergence. Use justified precision-specific tolerances owned
by that system's tests. Budget derivatives can amplify roundoff by `1/dt`;
justify local absolute tolerances rather than loosening every observable.

### Statistical runtime tests

Run a representative case long enough to compare converged statistics. Mark
expensive runtime cases `gpu` and `slow`. State transient cutoff, required time
coverage, averaging window, quantities, and tolerances explicitly.

Separate internal consistency of the new run (for example scalar/spectral sums
and budget/flux relations) from agreement with reference statistics. Account for
the selected solver's weighting and reduction/diagnostic definitions.

Assess physical amplitudes, balances, spectral shapes, and relevant fluxes.
Calibrate finite-time tolerances using independent seeds or time blocks where
appropriate; visually similar curves are not a tolerance. Do not normalise away
an amplitude change unless that is explicitly outside the intended claim.
Model-specific metrics and limits are not universal defaults.

### References and comparisons

Generate references separately from tests. Keep complete normal reference runs:
original inputs, configured outputs, restarts, timing output, and authentic
`output.log`. Use `FlucsLogHandler` for capture; do not reconstruct logs or invent
provenance messages. Preserve reference inputs/settings except agreed controls
needed for reference generation. References remain read-only during tests;
copy inputs and necessary restart/assets into isolated directories.

Compare fields and diagnostics at matching actual simulation times. A run may
step beyond the requested `time.tfinal`; evaluate reference solutions at the
recorded time(s).

Compare numerical NetCDF data rather than file bytes. Fill masked values with
NaN before comparisons and reject missing/nonfinite data; do not let masking or
NaN-skipping averages hide failures. Accumulate comparison norms in double
precision. Separate metadata differences from numerical differences.

GPU atomic reductions may differ by a few ULPs. Distinguish these from changed
fields or systematic errors, and use a same-code repeat when needed. Chaotic
instantaneous divergence is not automatically statistical disagreement. Do not
silently regenerate references or widen tolerances to make a failure pass.

## Reuse the testing framework

External repositories inherit substantial infrastructure by loading the shared
plugin in `tests/conftest.py`:

```python
pytest_plugins = ["flucs.testing.pytest_plugin"]
```

The [pytest plugin](src/flucs/testing/pytest_plugin.py) provides:

- Registered `cpu`, `gpu`, and `slow` markers and strict marker checking.
- Default `not slow` selection, with explicit `-m` replacing that default.
- A session-cached CUDA allocation/synchronisation probe before GPU setup.
- GPU skips when CUDA is unavailable; compilation/numerical failures after a
  successful probe remain failures.
- Automatically collected suite inventory through `--flucs-help`.
- A `tolerance(precision)` fixture returning `np.finfo(dtype).eps`, with
  `"single"` selecting `np.float32` and `"double"` selecting `np.float64`.

Tests requesting `tolerance` must supply `precision` through parametrization or
another fixture. The returned value is machine epsilon; choose justified
multipliers and absolute scales in the consuming test. Keep
`tests/conftest.py` loading the plugin even when it defines no local fixtures,
and remove duplicated epsilon fixtures from system repositories.

It does not supply physical expectations, reference data, or universal numerical
tolerances. Keep those in the system repository. Avoid duplicating the plugin's
epsilon fixture, marker policy, CUDA probes, or help inventory locally.

[create_test_system](src/flucs/testing/__init__.py) copies an input into a
caller-supplied directory and constructs real input, solver, and system objects:

```python
from pathlib import Path

from flucs.testing import create_test_system

source_input = Path("/path/to/reference/input.toml")
case_directory = Path("/path/to/unused-case-directory")

with create_test_system(
    source_input,
    case_directory,
    override={
        # Setup
        "setup.precision": "single",
        # Time
        "time.tfinal": 1.0,
    },
) as (flucs_input, solver, system):
    solver.run()
    # Compare the relevant fields/outputs against the intended expectation.
```

In pytest, use `tmp_path` for the isolated directory and mark the test explicitly.
The helper constructs but does not run or compile the simulation; `solver.run()`
performs that lifecycle. Copy any required restart/extra assets separately.
Existing `input.toml` is never overwritten. On exit, kernel bindings and original
signal handlers are restored/cleaned up; generated files remain for inspection.
Normal run logging is supplied by the CLI; tests using `solver.run()` directly
should use `FlucsLogHandler` when capturing a normal log is required.

Run commands from the repository so its conftest loads:

```bash
pytest --flucs-help
pytest                         # default: exclude slow tests
pytest -m cpu                  # all CPU tests, including slow ones
pytest -m 'gpu and not slow'
pytest -m gpu                  # all GPU tests, including slow ones
pytest -m ''                   # entire suite
pytest tests/path/test_file.py -k relevant_behaviour
pytest -rP                     # display captured output for passing tests
```

Help collects the full inventory without executing tests or fixtures. From a
parent directory, specify the repository path (`pytest <repo> --flucs-help`).
GPU tests being skipped does not establish numerical correctness. CPU-only
imports/tests should work without CuPy; normal flucs imports must not require
pytest.

## Contributing to core and maintaining correctness

Core tests cover framework behaviour and shared numerical algorithms. Follow
[tests](tests) and the current test suite, rather than importing every physical
model or adopting a model's turbulence statistics as a solver unit test.
Use the selected solver's support models and fixtures for numerical tests;
its guide identifies the relevant files. Keep test support out of production
plugin registration.

Prefer a small set of focused behaviour tests with independent expectations.
Use ordinary pytest functions, visible inputs/tolerances, and explicit
parameterisation where configurations exercise a meaningful distinction. Avoid
tests for every helper, assertions unrelated to the claim, generic scenario
registries, and exhaustive configuration products without a concrete purpose.

Keep helpers/fixtures above tests, use production names, and organise overrides
by TOML section. Reuse maintained runtime inputs with local overrides instead of
many almost-identical TOMLs. Module-scoped compilation reuse needs explicit
state reset and cleanup; measure compilation and execution cost before changing
`slow` marks. Audit every consumer before modifying a shared test input.

Follow [pyproject.toml](pyproject.toml): Ruff, nominal 80-column width, explicit
mathematical code, and consistent physical names/field ordering. Preserve nearby
style and unrelated changes; avoid abstractions that hide a short model-specific
calculation. Do not hand-edit generated `_version.py`, metadata, or caches.

```bash
ruff check src tests
ruff format --check src tests
```

Start validation with relevant checks and selected tests. Use appropriate CUDA
resources for GPU execution; a CPU parse/lint check does not compile model CUDA.
Inspect the current CI workflows for their local checks and hardware coverage.
When reviewing a new system or substantial rewrite, compare the changed files
with their maintained counterparts and check that departures from their
structure or conventions are explained by the model, interface, or task.

Before changing a shared interface, inspect Python definitions/overrides/callers,
CUDA declarations/implementations, every supported timestepper, and affected
plugins. Apply the same producer/consumer audit to defaults, diagnostic schemas,
and restart dictionaries. Determine whether a failing test exposes wrong
production behaviour, a wrong expectation, or outdated documentation before
changing a contract. Model-specific assumptions should remain in model code.

| Symptom | First checks |
| --- | --- |
| System not listed | Active environment, plugin installation, entry-point name |
| CUDA unavailable | CuPy extra/toolkit/device; distinguish skip from successful execution |
| Kernel compilation failure | Matching signatures, flags, precision, include paths, template names |
| Invalid input | Inherited defaults, dotted key, conversion, model constraints |
| Instability or wrong evolution | Solver guide, equation conventions, stability controls, state ownership |
| Missing diagnostics | Supported diagnostic names, output group, `save_steps`, disk-write cadence |
| Unexpected restart | Selected file, saved timestep/input, time reset, additional run duration |
| Numerical comparison failure | Matched settings/times, missing data, precision, stochastic state, reduction noise |

Report what changed, why, checks actually run, and remaining limitations. Keep
this guide updated when documented interfaces or workflows change. Citation
instructions are in [README.md](README.md) and [CITATION.cff](CITATION.cff).
