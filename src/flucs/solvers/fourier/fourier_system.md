# Working with Fourier systems

Read the [core agent guide](../../../../AGENTS.md) first for installation,
configuration, shared services, and regression/statistical testing. Read this
guide before running, implementing, testing, or modifying a `FourierSystem`,
including when working in an external system repository.

## Scope and source map

`FourierSolver` evolves systems on a triply periodic domain using pseudospectral
Fourier methods. Singleton dimensions support lower-dimensional models. Physical
equations are supplied by `FourierSystem` subclasses; they should almost never
require changes to the solver. Use existing linear/nonlinear interfaces,
forcing, and optional completion hooks for model-specific operations.

| Source | Responsibility |
| --- | --- |
| [fourier_solver.py](fourier_solver.py) | Run loop and timestepper registry |
| [fourier_system.py](fourier_system.py) | Grids, storage, transforms, dealiasing, CFL, lifecycle |
| [fourier_system.toml](fourier_system.toml) | Shared Fourier defaults |
| [fourier_system.cuh](fourier_system.cuh) | Model hook declarations and shared CUDA assembly |
| [timesteppers](timesteppers) | Python allocation/orchestration and CUDA evolution |
| [cuda](cuda) | Indexing, forcing, reductions, propagators, and damping helpers |
| [fourier_system_diagnostics.py](fourier_system_diagnostics.py) | Common diagnostics |

Consult the papers cited by the selected plugin and the
[flucs paper](https://arxiv.org/abs/2610.40794v1) for equations, normalisation,
physical assumptions, and validation. Check the current source for implemented
options and differences from published models.

## Implementation examples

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

For short restart regression and statistical runtime comparisons, read
`tests/krehm_fourier/` at the KREHM repository root, outside the source directory
listed above.

The fluid ITG and ETG repositories provide simpler focused examples. Core's
[TestFourierSystem](../../../../tests/support/fourier/fourier.py) and matching CUDA/TOML
files illustrate numerical tests with explicit equations. This support model
is not a production system or a dependency for external physical plugins.

## Starting a Fourier run

Follow the core guide to install core and the chosen plugin together. For the
KREHM example, `flucs --list` should include `FourierSolver` and `KREHMFourier`.
Generate an input in a new directory:

```bash
mkdir -p /path/to/new-run
flucs --io_path /path/to/new-run --init KREHMFourier
```

Check `[setup]` selects the intended solver/system. Configure physical parameters,
box lengths, resolution, initial conditions, forcing, time controls, and outputs.
The numerical defaults accompany `FourierSystem`; the plugin adds model defaults.
Choose retained resolution and padding together, as described below. A generated
input still needs configuration for a meaningful physical experiment.

## Runtime lifecycle

Normal execution is a production run. `flucs -t N` instead advances N timing
steps and exits without setting up production outputs; it does not continue into
a production run. The CLI invokes Nsight Systems for timing mode, so the profiling
tools must be available.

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

`create_test_system(...)` constructs the objects but does not initialise field
storage. Run the solver before reading evolved fields; use the initialisation
hooks for operations that must precede evolution.

Do not access allocated arrays or bound kernels before their lifecycle phase.
Keep parent calls at the appropriate point in overridden methods. `ready()`
restores fields, time, timestep, and forcing state; timestepper histories have
separate setup/reset requirements. Reusing an object is not automatically
identical to constructing a fresh run.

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
`dX/dt + L X + N[X] = F[X]`, where `X` is the vector of fields.
The linear propagator approximates `exp(-dt*L)`, and
explicit terms are subtracted by the timestepper. For example, advection
`dX/dt + c*dX/dx = 0` has matrix entry `i*c*kx`. A positive physical source on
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
propagation. Consult [Fourier defaults](fourier_system.toml)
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

See [Fourier CUDA declarations](fourier_system.cuh)
and [timesteppers](timesteppers) for precise signatures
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
[fourier_system_forcing.py](fourier_system_forcing.py)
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
retained resolution, not only the transform dimensions. See "Comparison of
dealiasing methods" in the [flucs paper](https://arxiv.org/abs/2610.40794v1).

`create_dealiased_operation()` supplies a reusable transform pipeline. Its first
callback produces Fourier intermediates; inverse transforms produce real-space
intermediates; the second callback forms products; forward transforms produce
Fourier output. Callbacks receive the operation's memory dictionary, and an
optional allocator supplies additional scratch. Combining first/second
intermediates saves memory when the callbacks respect aliasing.

A nested expression such as a Poisson bracket containing another Poisson bracket 
needs an explicit plan for intermediate spectral support. System code can compose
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

Register the plugin entry point as described in the core guide. Keep the
solver-specific methods and resources together so installed plugins can locate
their CUDA sources and defaults.

The `.cu` translation unit includes the shared Fourier header. Python module
options define constants, flags, dimensions, include roots, and templated kernel
names; CuPy compiles the module and binds registered kernels. Keep Python
argument types and CUDA declarations consistent. Use `FLUCS_FLOAT` and
`FLUCS_COMPLEX`, retaining double time arguments. Required model hooks and
selected forcing branches must compile for the configurations being supported.

## Fourier diagnostics and restart state

Use [Fourier reductions](fourier_system_reductions.py)
and common diagnostics where possible. Check whether their contract includes
half-spectrum weights, shell ranges, and all configured damping contributions.
Keep scalar, spectral, and flux definitions physically consistent. Filter or
transform a copy when diagnostic work would otherwise mutate solver fields.

Fourier restart fields must represent raw solver storage. The inherited
`prepare_restart_data()` reads saved box dimensions from `input_file`; preserve
that metadata. When resolution changes, it copies common integer Fourier modes
and zeros newly introduced modes. At unchanged box lengths these correspond to
the same physical wavenumbers; check retained-mode and reality constraints.

Changing box lengths only emits a warning: existing coefficients are reused by
integer-mode index and thus reinterpreted at the new physical wavenumbers. This
is not interpolation at fixed physical wavenumber or a generally supported box
remapping procedure. Do not assume that changing the box preserves the physical
state; establish the intended transformation separately.

Generic Ornstein--Uhlenbeck forcing state is not saved in restart data. A restart
can begin a different stochastic realisation; fields and the configured seed
alone do not guarantee bitwise continuation. Review model-specific state needs.
Shared restart selection and timing semantics are in the core guide.

## Fourier-specific verification

Use the core guide's regression/statistical structure for physical models.
KREHM's tests provide worked examples of single/double short restart evolution,
scalar/spectral consistency, budgets, and statistical spectra/flux comparisons.
Its metric choices and numerical limits are examples, not universal defaults.

The current physical-system reference cases use these directories under both
`regression/` and `statistics/` in each system's test directory:

| System | Reference case |
| --- | --- |
| KREHM (`krehm_fourier`) | `imbalanced_no_barrier` |
| Collisional ETG (`collisional_etg_fourier`) | `adkins2023_baseline` |
| Cold-ion ITG (`cold_itg_2d_fourier`) | `ivanov2020_baseline` |

Regression cases contain `single/` and `double/` reference runs. Statistical
reference files live directly inside the named case directory. Test modules
remain alongside the case directories; resolve each reference path explicitly.
Add a distinct case directory for additional physical setups, following the
layout in the core guide.

For additional focused checks, an independent CPU linear matrix supports the
existing health check. Nonlinear reference calculations must match derivative
signs, FFT scaling, retained modes, and the chosen treatment of compound terms.
When comparing spectra, establish whether reductions already restore the missing
negative-`ky` contributions; do not apply multiplicity weights twice. When
checking budgets, include every configured forcing/damping contribution.

For core numerical development, use
[TestFourierSystem](../../../../tests/support/fourier/fourier.py) and the
[Fourier tests](../../../../tests/solvers/fourier). The
[core conftest](../../../../tests/conftest.py) exposes this support model through
a scoped lookup fixture without installing a production entry point. Follow
existing focused tests for timestepper, reduction, grid, and transform changes.
Tests should select configurations that exercise the changed behaviour rather
than expanding every combination by default.

When changing Fourier hooks, inspect the CUDA declaration, model implementations,
all timestepper callers, compilation flags, and diagnostic consumers. Trace
Python and CUDA together; valid Python does not establish that CUDA compiles.

## Troubleshooting numerical behaviour

For unstable or incorrect evolution, check equation signs, FFT normalisation,
field/history ordering, CFL, retained modes/padding, and stage-buffer ownership.
For a failure confined to forced runs, also inspect stage fields/times and
conjugate-partner reads. For nested nonlinear expressions, isolate intermediate
operations to distinguish aliasing from a different discretisation.

Report whether raw evolved fields or only diagnostics were compared. Separate
field errors, reduction nondeterminism, restart remapping, and stochastic
realisation changes before attributing a difference to the solver.
