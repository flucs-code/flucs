# flucs
$\texttt{flucs}$ is a general GPU-native framework for solving systems of partial
differential equations. This base $\texttt{flucs}$ repository contains
the `solvers` that can be used to evolve the available `systems` that are housed 
in separate repositories within the [flucs-code](https://github.com/flucs-code)
organisation. These repositories must be installed separately; see the instructions 
below.

If you use any part of $\texttt{flucs}$ in your research, including the core
repository or any of its system repositories, please cite:

> T. Adkins and P. G. Ivanov (2026), *flucs: a modular GPU-native framework for
fluid and plasma turbulence*, [arXiv:2610.40794v1](https://arxiv.org/abs/2610.40794v1).

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).
Please also follow any additional citation guidance provided by the system
plugin you use.

An AGENTS.md file is available for inspecting and modifying the code base using 
agentic AI tools. It includes details of the code structure, recommendations on
best-practise implementation, and common pitfalls to avoid. It is recommended that
you prompt your agents to read this file before asking them details about the code,
as doing so will reduce token usage.

## Installation

The following dependencies must be installed prior to installing $\texttt{flucs}$:

- Python (version 3.10, or higher)
- [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) (version 11, or
  higher)

$\texttt{flucs}$ is currently not available on PyPI, and so must be installed
from the source code. This will install both the Python library
and the `flucs` command line tool.

To begin, clone the GitHub repository and enter the directory:

```console
$ git clone https://github.com/flucs-code/flucs
$ cd flucs
```

It is recommended to install $\texttt{flucs}$ to a fresh virtual environment:

```console
$ python -m venv venv
$ source venv/bin/activate
```

$\texttt{flucs}$ may then be installed using `pip`:

```console
$ pip install -e .[cuda13]
```

Including `[cuda13]` in the above command will install [`cupy`](https://cupy.dev/) 
for CUDA version 13. This may instead be replaced with `[cuda12]` or `[cuda11]` for 
those using older CUDA toolkits. A CUDA installation is required in order to access
most of the functionality of the library.

When you are finished, the virtual environment can be deactivated using:

```console
$ deactivate
```

For users of `uv`, the equivalent recommended steps are:

```console
$ uv venv
$ source .venv/bin/activate
$ uv sync --extra cuda13    # Or cuda12, cuda11
$ deactivate
```

## Installation for `systems`

After installing $\texttt{flucs}$ as described above, `systems` can be installed as
plugins in the same virtual environment.

For example, if using `pip`:

```console
$ git clone https://github.com/flucs-code/flucs_fluid_itg
$ cd flucs_fluid_itg
$ pip install -e .
```

If using `uv`, the steps are identical except that `uv pip install` should be
used instead.

After installing a plugin, verify it was registered correctly:

```console
$ flucs --list
```

This will display all installed `solvers` and `systems`. 

## Developer tools

To install all developer tools, the project should be installed using the `dev`
dependency group:

```console
$ pip install --upgrade pip            # You may need a later version of pip
$ pip install -e .[cuda13] --group dev
```

The `dev` group will be installed automatically when installing with `uv sync`.

### Formatting

The project is formatted and linted using [Ruff](https://docs.astral.sh/ruff/). 
It is recommended that developers make use of these tools, as any pull requests 
failing these checks will be blocked from merging.

To format a specific file:

```console
$ ruff format <path to file>
```

To lint the a specific file:

```console
$ ruff check <path to file> [--fix]
```

The `--fix` flag is optional, and will automatically correct many issues. Note 
that  both the `format` and `check` commands will also apply recursively if run 
on a directory (such as `flucs/src`). 

### Testing

From the repository directory, run `pytest` for the default suite. For more 
information about test coverage, markers, and commands to select other tests, 
use:

```console
$ pytest --flucs-help
```

System and solver repositories can reuse the help guide, automatic test
discovery, markers, and CUDA availability checks by adding this to their
`tests/conftest.py`:

```python
pytest_plugins = ["flucs.testing.pytest_plugin"]
```

The plugin excludes slow tests by default and rejects unregistered markers;
no additional pytest configuration is needed for either behaviour. An explicit
`-m` expression, whether supplied on the command line, in `PYTEST_ADDOPTS`, or
in repository configuration, replaces the default selection. Use `-m ""` to
include every test.

Tests should be marked explicitly, for example with `@pytest.mark.gpu`.
Run `pytest --flucs-help` from that repository to list its own tests. From a
parent directory, pass the repository path: `pytest <repository> --flucs-help`.
