"""
Shared pytest help, test discovery, markers, and CUDA availability checks.
"""

import os
import pathlib as pl
import shlex

import numpy as np
import pytest

from flucs import cupy as cp
from flucs.flucs import CUPY_IMPORT_ERROR

_GPU_UNAVAILABLE_REASON = pytest.StashKey[str | None]()

FLUCS_HELP = """
{title}
{underline}

Tests are marked as cpu or gpu. Either category may also be marked as slow.
By default, slow tests are excluded. GPU tests are skipped if a CUDA device
is unavailable.

{categories}

Selection
---------

pytest                         Default marker selection: {default_selection}
pytest -m cpu                  All CPU tests
pytest -m "gpu and not slow"   Fast GPU tests only
pytest -m gpu                  All GPU tests
pytest -m slow                 Slow tests only
pytest -m ""                   Entire suite

An explicit -m expression replaces the default marker expression. Therefore,
-m gpu includes slow GPU tests. Help lists all tests in the requested paths,
ignoring -m and -k, without executing fixtures or tests.
"""


################################################################################
# Helpers
################################################################################


def _marker_expression(config, *, include_command_line=False):
    """
    Use the last supplied marker expression, or exclude slow tests.
    """
    # PYTEST_ADDOPTS may contain quoted expressions such as -m "not slow".
    options = config.getini("addopts") + shlex.split(
        os.environ.get("PYTEST_ADDOPTS", "")
    )
    if include_command_line:
        options += list(config.invocation_params.args)

    expression = "not slow"
    for index, option in enumerate(options):
        if option == "--":
            break
        if option == "-m":
            expression = options[index + 1]
        elif option.startswith("-m"):
            expression = option[2:].removeprefix("=")
    return expression


################################################################################
# Command-line help
################################################################################


def pytest_addoption(parser):
    """
    Register shared marker checking and the test-suite help option.
    """
    parser.addini(
        "strict_markers",
        "Reject markers not registered in the markers configuration.",
        type="bool",
        default=True,
    )
    group = parser.getgroup("flucs", "flucs testing")
    group.addoption(
        "--flucs-help",
        action="store_true",
        help="Show flucs test coverage and selection commands, then exit.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """
    Collect the full inventory for help, including slow tests.
    """
    if config.getoption("flucs_help"):
        config.option.markexpr = ""
        config.option.keyword = ""


def pytest_collection_finish(session):
    """
    Print test names and markers grouped by category and file.
    """
    if not session.config.getoption("flucs_help") or session.testsfailed:
        return

    # Collapse parameterized cases, retaining their CPU/GPU and slow marks.
    categories = {"cpu": {}, "gpu": {}}
    for item in session.items:
        path = pl.Path(os.path.relpath(item.path, session.config.rootpath))
        name = item.originalname or item.name
        is_slow = item.get_closest_marker("slow") is not None
        for category, files in categories.items():
            if item.get_closest_marker(category) is not None:
                tests = files.setdefault(path, {})
                tests.setdefault(name, set()).add(is_slow)

    # List files by depth and path; preserve function order within each file.
    indent = 3 * " "
    lines = []
    for category, files in categories.items():
        lines.append(f"{category}:")
        for path in sorted(
            files, key=lambda path: (len(path.parts), str(path))
        ):
            lines.append(f"\n{indent}{path.as_posix()}:")
            for name, slow_marks in files[path].items():
                suffix = ""
                if slow_marks == {True}:
                    suffix = " (slow)"
                elif True in slow_marks:
                    suffix = " (some cases slow)"
                lines.append(f"{2 * indent}- {name}{suffix}")
        lines.append("")

    title = f"{session.config.rootpath.name} test suite"
    print(
        FLUCS_HELP.format(
            title=title,
            underline="=" * len(title),
            categories="\n".join(lines).rstrip(),
            default_selection=_marker_expression(session.config) or "all tests",
        ),
        end="",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    """
    Stop after help collection without running fixtures or tests.
    """
    if session.config.getoption("flucs_help") and not session.testsfailed:
        return True


################################################################################
# Markers and CUDA availability
################################################################################


def pytest_configure(config):
    """
    Register test categories and apply shared selection and marker checks.
    """
    config.addinivalue_line("markers", "cpu: does not require a CUDA device")
    config.addinivalue_line("markers", "gpu: requires a CUDA device")
    config.addinivalue_line("markers", "slow: expensive tests (cpu or gpu)")

    # Older pytest releases read the option rather than the ini setting.
    config.option.strict_markers = config.getini("strict_markers")

    # Preserve explicit expressions, including -m "" to select every test.
    # Help must collect the full inventory rather than the default selection.
    if not config.getoption("flucs_help"):
        config.option.markexpr = _marker_expression(
            config, include_command_line=True
        )


def _probe_gpu():
    """
    Check if there is an available CUDA device.
    """
    if cp is None:
        return f"CuPy is unavailable: {CUPY_IMPORT_ERROR}"

    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return "CUDA reported no available devices"

        probe = cp.zeros(1)
        cp.cuda.get_current_stream().synchronize()
        del probe
    except Exception as error:
        return f"CUDA availability check failed: {error}"

    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """
    Skip GPU tests before setup when a CUDA device is unavailable.
    """
    if item.get_closest_marker("gpu") is None:
        return

    # Keep the probe result on the session, including a successful None.
    if _GPU_UNAVAILABLE_REASON not in item.session.stash:
        item.session.stash[_GPU_UNAVAILABLE_REASON] = _probe_gpu()

    reason = item.session.stash[_GPU_UNAVAILABLE_REASON]
    if reason is not None:
        pytest.skip(reason)


################################################################################
# Fixtures
################################################################################


@pytest.fixture
def tolerance(precision):
    """
    Machine epsilon for the selected precision.

    Tests supply precision and choose their own tolerance multipliers.
    """
    dtype = {"single": np.float32, "double": np.float64}[precision]
    return np.finfo(dtype).eps
