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
callers. Follow links selectively rather than reading all solver code first.

| Task | Start with |
| --- | --- |
| Run an existing system | Scientific references, installation/run workflow, configuration |
| Implement equations | Architecture, KREHM example, Fourier conventions, new-system workflow |
| Add forcing or diagnostics | System implementation, extension hooks, diagnostics/output |
| Analyse saved results | Output/restart conventions and postprocessing |
| Test a physical system | Regression/statistical tests and shared testing tools |
| Develop core infrastructure | Core testing and change discipline |

## Architecture and extension philosophy

**Implement physical equations in system plugins. Almost every new problem
should use the existing solver without changing it.** For `FourierSolver`, the
central domain assumption is triply periodic boundary conditions; lower-dimensional
systems use singleton dimensions. The solver does not prescribe a particular
plasma model. Linear and nonlinear terms, forcing, auxiliary calculations, and
constraints should normally be expressed through the system interfaces and
optional hooks already provided.

Before proposing solver changes, trace the relevant extension points. A new
physical term or a need to project fields at a stage boundary is ordinarily a
system implementation task. Shared numerical changes need a specific reason
that the existing interfaces cannot express the required operation.

| Component | Responsibility | Main source |
| --- | --- | --- |
| CLI and discovery | Installed plugins, run modes, logging entry point | [flucs.py](src/flucs/flucs.py) |
| Input | Defaults, TOML, overrides, object construction | [input.py](src/flucs/input.py) |
| Generic system | Precision, compilation, diagnostics/output lifecycle | [flucs_system.py](src/flucs/systems/flucs_system.py) |
| Generic solver/timestepper | Abstract numerical interfaces and stopping | [flucs_solver.py](src/flucs/solvers/flucs_solver.py) |
| Fourier solver | Run loop and timestepper selection | [fourier_solver.py](src/flucs/solvers/fourier/fourier_solver.py) |
| Fourier system base | Grids, transforms, storage, dealiasing, CFL, shared hooks | [fourier_system.py](src/flucs/solvers/fourier/fourier_system.py) |
| Physical system | Equations, physical parameters, model kernels and diagnostics | External plugin |
| Diagnostics and output | Variables, caches, scheduling, serialization | [diagnostic.py](src/flucs/diagnostic.py), [output.py](src/flucs/output.py) |
| Restart and analysis | Saved state and postprocessing | [restart.py](src/flucs/restart.py), [postprocessing.py](src/flucs/postprocessing.py) |
| Testing | Isolated construction and reusable pytest integration | [testing](src/flucs/testing) |

Python entry points connect installed packages:

- `flucs.solvers` registers solver classes, currently `FourierSolver`.
- `flucs.systems` registers physical system classes from plugins.
- `flucs.output` registers output implementations, currently `text` and `netcdf4`.

See [pyproject.toml](pyproject.toml) for registration, dependencies, and tools.
A system plugin is installed separately into the same environment as core.
`FlucsInput` constructs and links the chosen system and solver; the solver
constructs its selected timestepper. Registering an output implementation is
separate from defining a physical diagnostic.

The architecture above is general. The Fourier-specific guidance below should
remain a distinct section when additional solvers are introduced.

## Scientific references and examples

Before running, interpreting, or changing a physical model, read the papers
cited by its repository, source docstrings, or maintained inputs. Establish the
equations, normalisation, field definitions, parameter meanings, and physical
limits. For the currently documented systems, also consult the
[FLUCS paper](https://arxiv.org/abs/2610.40794v1). Use the paper for the mathematical
model and the current source for implemented options and numerical conventions.
Check for differences rather than assuming either describes every runtime case.

**Use [flucs_krehm](https://github.com/flucs-code/flucs_krehm) as the primary
implementation example.** It exercises most common paths, including model
forcing, scalar/spectral diagnostics, fluxes, and postprocessing. Within its
`src/flucs_krehm/krehm_fourier/` directory, read:

1. `krehm_fourier.py`: declarations, parameter validation, kernel registration,
   nonlinear orchestration, initialisation, and CPU linear reference.
2. `krehm_fourier.cu`: linear matrix, derivative/product kernels, explicit terms,
   forcing, and diagnostic functors.
3. `krehm_fourier.toml`: defaults and physical/runtime options.
4. `krehm_fourier_forcing.py`: forcing selection and compilation constants.
5. `krehm_fourier_diagnostics.py` and `postprocessing/`: physical budgets,
   spectra, fluxes, and analysis.
6. `tests/`: short restart regression and statistical runtime comparisons.

The fluid ITG and ETG repositories provide simpler focused examples. Core's
[TestFourierSystem](tests/support/fourier/fourier.py) and matching CUDA/TOML
files illustrate numerical tests with explicit equations. This support model
is not a production system or a dependency for external physical plugins.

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

Choose `cuda12` or `cuda11` instead when appropriate to the installed toolkit.
GPU execution requires working CuPy/CUDA, not merely a successful installation.
Install developer dependencies when working on code/tests; see the README's
`dev` dependency group and `uv` alternative.

Prefer a maintained input from the system repository or generate defaults in a
new run directory. For KREHM:

```bash
mkdir -p /path/to/new-run
flucs --io_path /path/to/new-run --init KREHMFourier
```

Inspect the generated `input.toml` before running. Defaults are a starting point,
not a validated physical experiment. Configure box lengths, resolution, physical
parameters, initial conditions, duration, timestep/CFL controls, forcing,
diagnostics, and restart behaviour using the model's references.

```bash
flucs --io_path /path/to/new-run
flucs --io_path /path/to/new-run --override time.dt_max 0.001
```

Normal execution defaults to run mode; `--run` is also explicit. Overrides use
alternating dotted keys and values. Input and outputs share the input directory;
normal runs write `output.log`. Inspect the reported final time, timestep, CFL,
health checks, diagnostics, and restart rather than assuming exit alone proves
scientific correctness. Use separate directories for separate experiments.

`flucs -t N` runs N timing steps and exits, without production diagnostic output;
it does not warm up and then continue a production run. The current CLI invokes
Nsight Systems for this mode, so its profiling tools must be available. Use
`flucs --help` for other modes. `--clean` removes output/restart files: use it
only when discarding those run products is intended.

## Configuration, lifecycle, and shared services

Defaults live in TOML files alongside system classes with matching module stems.
They are loaded through the class hierarchy: generic system, solver-specific
system base, then physical system. User TOML is applied over defaults, followed
by command-line overrides. Dotted access such as `input['time.dt_max']` reads the
resolved configuration. New settings need defaults at the appropriate layer.

Solver/system classes are selected from the input file during construction;
command-line overrides are not a general mechanism to replace those types.
Resolved input becomes read-only after initialisation. Conversion uses default
value types and is not a complete physical schema validator: model code must
validate ranges, finiteness, dimensions, and cross-parameter constraints. Check
conversion before relying on a guard to reject the original input value.

The current Fourier run follows this lifecycle:

1. Construct input, system, solver, and timestepper. System construction
   interprets parameters; construction is not compilation or simulation.
2. `system.setup()` establishes restart/timing state, transforms, grids, and
   storage; `timestepper.setup()` establishes its own arrays and state.
3. Production runs set up outputs and diagnostics.
4. Compile system CUDA, including optional initialisation kernels, register
   runtime kernels, and bind them.
5. Set initial conditions, run health checks, and report memory.
6. Call system and timestepper `ready()` to initialise the run.
7. Run initial diagnostics. Each iteration increments `current_step`, calls
   `begin_time_step()`, executes the timestepper, advances `current_time`, calls
   `finish_time_step()`, then processes diagnostics, output, and restarts.
8. Force final diagnostics/output/restart writes at loop completion.

Do not access allocated arrays or bound kernels before their lifecycle phase.
Keep parent calls at the appropriate point in overridden methods. `ready()`
restores fields, time, timestep, and forcing state; timestepper histories have
separate setup/reset requirements. Reusing an object is not automatically
identical to constructing a fresh run.

Core provides precision types, module definitions, `KernelWrapper` and kernel
collections, temporary arrays, logging through `flucsprint`/`FlucsLogHandler`,
diagnostic scheduling/caches, output writers, restart management, and common
analysis/testing tools. Reuse these rather than introducing parallel machinery.
Kernel/module utilities are in [utilities/cupy.py](src/flucs/utilities/cupy.py).

## Fourier conventions and extension points

### Fields, signs, and ownership

Fourier arrays have axis order `(z, x, y)`, with `y` contiguous. Each field-history
slot has shape `(number_of_fields, nz, nx, half_ny)`, where
`half_ny = ny // 2 + 1`. Real-space storage uses `(nz, nx, ny)` after any leading
field/intermediate axis. Preserve one field ordering across equations, Python,
CUDA, aliases, diagnostics, and tests. CUDA field-major indexing is normally
`index + field * HALFSIZE`.

The R2C layout stores the nonnegative `ky` half-spectrum. Respect Hermitian
symmetry, self-conjugate modes, zero modes, and retained-mode masks. Physical
spectral sums need the appropriate multiplicity; determine whether a reduction
already applies it before adding weights. Use the shared indexing/wavenumber
helpers rather than reconstructing them in model kernels.

The spatial derivative convention is `+i*k`. The linear matrix and explicit
terms represent terms on the left of the evolution equation: schematically,
`dU/dt + L U + N = F`. The linear propagator approximates `exp(-dt*L)`, and
explicit terms are subtracted by the timestepper. For example, advection
`du/dt + c*du/dx = 0` has matrix entry `i*c*kx`. A positive physical source on
the right contributes with the opposite sign to the explicit-term accumulator.
Check both model hooks and timestepper callers when implementing signs.

Stored fields use forward-normalised Fourier coefficients (`norm='forward'`
for NumPy/CuPy reference FFTs). Low-level cuFFT transforms are unnormalised;
nonlinear Fourier products in the standard path are scaled with
`DFT_FULLSIZE_FACTOR = 1/full_size` when assembled into explicit terms. Follow
the existing operation's scaling exactly once. Reference transforms must use
matching axes and normalisation.

`fields` is a ring of physical storage arrays. `get_fields(0)` selects the
logical current slot and returns the writable CuPy array, not a copy. The solver
increments `current_step` before stepping: during a step it identifies the
output being solved for; the known input is in the previous slot. Model aliases
may be views into fixed slots, not logical current-state accessors.

Derivative/product arrays may alias. Read required inputs before overwriting
them and preserve pointer lifetimes. `keep_previous_stage_alive=True` retains
distinct RK stage buffers; only disable it after establishing that every model
stage read permits aliasing. Cross-mode reads, including conjugate partners for
forcing, cannot safely read a buffer being overwritten by other threads.

Fields and `dt` follow `system.float`/`system.complex` and CUDA
`FLUCS_FLOAT`/`FLUCS_COMPLEX`. Accumulated time is always `system.time_float`
(double); CUDA time arguments remain `const double current_time` in either
field precision. Match signatures and host casts.

### Numerical choices

The supported timestepper registry is in `FourierSolver`: currently `ab3`,
`rk4`, `ssprk3`, and `ssprk3e`. These use integrating factors and Padé linear
propagation. Consult [Fourier defaults](src/flucs/solvers/fourier/fourier_system.toml)
for controls. Standard SSPRK3 has backward propagators; `ssprk3e` is the
preferred third-order RK option in those defaults. AB3 has multistep startup and
history: do not assume full asymptotic order from its first step.

Model nonlinear kernels supply a CFL rate. Core handles timestep selection,
limits, and continuous/discrete updates. Linear-only evolution can still require
explicit terms when explicitly forced. Precomputed propagation must be
consistent with timestep changes and must not be used for a genuinely
time-dependent linear matrix. Hyperdissipation is shared machinery; avoid
silently counting an implemented damping contribution twice.

### Supported hooks

See [Fourier CUDA declarations](src/flucs/solvers/fourier/fourier_system.cuh)
and [timesteppers](src/flucs/solvers/fourier/timesteppers) for precise signatures
and stage-time arguments. Optional CUDA flags are established through the
system's module definitions; for example, define
`self.module_options.define_flag("COMPLETE_TIMESTEP_STAGE")` in
`setup_cuda_definitions()` when implementing that stage hook. Optional
completion hooks are no-ops when disabled.

A CUDA finish hook is still inside a per-mode kernel, not a grid-wide barrier.
Do not read neighbouring current fields as if every thread has finished writing
them. Use a separately launched operation from the Python lifecycle when the
calculation requires a completed global field.

| Purpose | Extension point and activation | When/where |
| --- | --- | --- |
| Physical parameters | `_interpret_input()` with parent call | System construction, Python |
| Initial fields | `_set_initial_conditions()`; preserve restart path | Initial-condition setup, Python |
| Additional run reset | `ready()` with parent call | Before evolution, Python |
| Compilation constants | `setup_cuda_definitions()` with parent call | Before CUDA compilation, Python |
| GPU-derived constants | `register_initialisation_kernels()`, `execute_initialisation_kernels()`, `setup_cuda_definitions_init()` | Optional temporary compilation before final runtime module |
| Linear matrix | `get_linear_matrix()` | Per-mode CUDA hook used by propagators |
| Nonlinear evaluation | `compute_nonlinear_terms()` and CUDA `add_nonlinear_terms()` | Explicit stage evaluation when nonlinear evolution is enabled |
| Forcing | `system_forcing_methods`, forcing classes, explicit/linear CUDA hooks | Selected `forcing.method`; flags select the relevant path |
| Stage projection/constraint | `complete_timestep_stage()` under `COMPLETE_TIMESTEP_STAGE` | CUDA stage completion; operates on local field aggregate |
| Final-step CUDA operation | `complete_finish_step()` under `COMPLETE_TIMESTEP` | CUDA finish kernel after current fields are stored |
| Host step operations | `begin_time_step()`, `finish_time_step()` | Around timestep execution; time advances before finish hook |

Forcing has shared methods as well as model-specific ones. Python defines
validation/constants and state; CUDA supplies physical contributions where
needed. The timestepper invokes `prepare_forcing()` after selecting `dt` and
before its first stage. Model forcing and injection diagnostics must use the
same field definitions, signs, and normalisation. See
[fourier_system_forcing.py](src/flucs/solvers/fourier/fourier_system_forcing.py)
and KREHM's forcing implementation.

## Dealiasing and compound nonlinear operations

Dealiasing is configurable; the `two-thirds` method name does not impose a
fixed padding fraction. `dimensions.n*` specify transform sizes and
`dealiasing.n*_unpadded` specify retained-grid sizes. Supplying one lets core
derive the other using `dealiasing.nonlinear_order`; supplying both controls the
padding explicitly. Retained-grid sizes must satisfy the current implementation's
odd-size checks. Choose adequate padding for the operation rather than assuming
an arbitrary supplied ratio is alias-free.

`phase-shift` offers spherical or polyhedral truncation; padding uses rectangular
truncation. Its `standard`, `low_memory`, and `in_place` memory choices trade
storage and performance. Consult the defaults and `_setup_*_dealiasing()` for
exact sizing/truncation behaviour. Compare accuracy and cost at the intended
retained resolution, not only the transform dimensions.

`create_dealiased_operation()` supplies a reusable transform pipeline. Its first
callback produces Fourier intermediates; inverse transforms produce real-space
intermediates; the second callback forms products; forward transforms produce
Fourier output. Callbacks receive the operation's memory dictionary, and an
optional allocator supplies additional scratch. Combining first/second
intermediates saves memory when the callbacks respect aliasing.

A nested expression such as a Poisson bracket of a Poisson bracket needs an
explicit plan for intermediate spectral support. System code can compose
multiple dealiased operations or evaluate a compound expression with suitable
padding and nonlinear order. Filtering the inner bracket and retaining its
broader spectrum until the outer operation are different discretisations.
Establish which represents the intended equations, where aliases can enter,
where derivatives/filters apply, and how each transform is normalised. Verify
the chosen construction with a suitable resolved calculation. These choices
belong in the system's nonlinear orchestration, not in a new solver loop.

## Implement a new physical system

Use KREHM as the primary reference, copying only the pieces the model needs.

1. Establish equations, normalisation, field order, dimensional restrictions,
   zero-mode treatment, and the linear/nonlinear/forcing split from the papers.
2. Create an installable plugin with a `flucs.systems` entry point mapping the
   public system name to its class. Subclass `FourierSystem` for Fourier models.
   Include Python, CUDA, and TOML resources in the installed package.
3. Keep the class module, `.cu` source, and default `.toml` stems aligned: core
   locates these resources from the class module. Declare `number_of_fields`,
   `number_of_dft_derivatives`, and `number_of_dft_bits` consistently.
4. Implement parameter interpretation/validation and required model allocations.
   Preserve parent behaviour in overridden lifecycle methods.
5. Implement the CUDA linear matrix. An independent CPU
   `compute_linear_matrix_reference()` enables the existing health check; its
   shape is `(nfields, nfields, nz, nx, half_ny)`. Avoid a reference that simply
   copies production results.
6. Register kernels using `KernelWrapper`, define model constants/flags, and
   construct nonlinear operations with the shared builder. Implement
   `compute_nonlinear_terms()` for the supplied stage fields/time, and assemble
   correctly scaled explicit terms in CUDA.
7. Add initial conditions or completion hooks as needed. Preserve inherited
   restart initialisation. Check constraints at the appropriate stage boundary.
8. Add supported diagnostics, optional forcing classes, and analysis scripts.
   Keep their field definitions and physical budgets aligned with evolution.
9. Install the package, check discovery, and construct regression/statistical
   tests appropriate to the model and intended claims.

A plugin's `pyproject.toml` registration has this form (replace the example
package/module/class with the actual implementation):

```toml
[project.entry-points."flucs.systems"]
MySystem = "my_plugin.my_system:MySystem"
```

The `.cu` translation unit includes the shared Fourier header. Python module
options define constants, flags, dimensions, include roots, and templated kernel
names; CuPy compiles the module and binds registered kernels. Keep Python
argument types and CUDA declarations consistent. Use `FLUCS_FLOAT` and
`FLUCS_COMPLEX`, retaining double time arguments. Required model hooks and
selected forcing branches must compile for the configurations being supported.

## Diagnostics, output, restarts, and analysis

### Diagnostics and output

Systems register diagnostic classes in `diags`; inherited diagnostics are
available through the class hierarchy. Subclass `FlucsDiagnostic`, declare
variables/dimensions with `FlucsDiagnosticVariable`, and declare configurable
options in `option_defaults`. Follow a maintained diagnostic for registration,
calculation, caching, and any required CUDA functors.

Use [Fourier reductions](src/flucs/solvers/fourier/fourier_system_reductions.py)
and common diagnostics where possible. Check whether their contract includes
half-spectrum weights, shell ranges, and all configured damping contributions.
Keep scalar, spectral, and flux definitions physically consistent. Filter or
transform a copy when diagnostic work would otherwise mutate solver fields.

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
`prepare_restart_data()` uses saved input for box/grid remapping: stored input
is part of this contract, not disposable metadata.

Use either `restart.restart_if_exists` or `restart.restart_from`, not both.
Relative restart paths are resolved against the run directory. Loading restores
the saved timestep as the initial timestep, even if `time.dt_max` differs.
`restart.reset_time` chooses zero or saved starting time; `time.tfinal` specifies
the additional interval from that starting time. Check matched final physical
times when comparing a restarted and reference run.

The generic OU forcing state is not saved as restart data; restarting can begin
a different stochastic realisation. Do not promise bitwise stochastic continuation
from fields and a configured seed alone. Inspect any model-specific state needs.

### Postprocessing

```bash
flucs --io_path /path/to/run --postprocess
flucs --io_path /path/to/run --postprocess <script-number> --help
```

Discovery combines generic, solver, and system scripts; select from the current
listing rather than hard-coding indices. Arguments after `--postprocess` go to
the script. Helpers named `_*.py` are excluded from script discovery.

Use `FlucsPostProcessing` for parser construction, file discovery, NetCDF loading,
complex reconstruction, and saving. Its loaders can concatenate run groups and
return restart boundaries: preserve those boundaries when differencing or
averaging and inspect input changes across groups. Do not integrate across gaps
or restart discontinuities. Follow the nearest maintained script's save options;
`post.save()` only saves when a save destination is supplied. Use physical
normalisations consistent with saved diagnostics, not assumptions about forcing.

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
      single/    # input, initial/final restarts, outputs, authentic log
      double/    # corresponding double-precision reference run
    statistics/
      test_<system_name>_statistics.py
      input.toml # plus reference outputs, log, and restart when produced
```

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
half-spectrum weights and the actual reduction/diagnostic definitions.

Assess physical amplitudes, balances, spectral shapes, and relevant fluxes.
Calibrate finite-time tolerances using independent seeds or time blocks where
appropriate; visually similar curves are not a tolerance. Do not normalise away
an amplitude change unless that is explicitly outside the intended claim.
KREHM's metric choices and limits are examples, not universal defaults.

### References and comparisons

Generate references separately from tests. Keep complete normal reference runs:
original inputs, configured outputs, restarts, timing output, and authentic
`output.log`. Use `FlucsLogHandler` for capture; do not reconstruct logs or invent
provenance messages. Preserve reference inputs/settings except agreed controls
needed for reference generation. References remain read-only during tests;
copy inputs and necessary restart/assets into isolated directories.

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

It does not supply physical expectations, reference data, or universal numerical
tolerances. Keep those in the system repository. Avoid duplicating the plugin's
marker policy, CUDA probes, or help inventory locally.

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
imports/tests should work without CuPy; normal FLUCS imports must not require
pytest.

## Contributing to core and maintaining correctness

Core tests cover framework behaviour and shared numerical algorithms. Follow
[tests](tests) and the current test suite, rather than importing every physical
model or adopting a model's turbulence statistics as a solver unit test.
[TestFourierSystem](tests/support/fourier/fourier.py) supplies explicit equations
for numerical checks; [conftest.py](tests/conftest.py) exposes it through a scoped
lookup fixture without registering a production entry point.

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
Inspect the current CI workflows rather than assuming they cover every local
check or hardware path.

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
| Instability or wrong evolution | Equation signs, FFT scaling, field order, CFL, padding, stage ownership |
| Missing diagnostics | Supported diagnostic names, output group, `save_steps`, disk-write cadence |
| Unexpected restart | Selected file, saved timestep/input, time reset, additional run duration |
| Numerical comparison failure | Matched settings/times, missing data, precision, stochastic state, reduction noise |

Report what changed, why, checks actually run, and remaining limitations. Keep
this guide updated when documented interfaces or workflows change. Citation
instructions are in [README.md](README.md) and [CITATION.cff](CITATION.cff).
