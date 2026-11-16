"""Tests for the statewalk exception hierarchy and Python 3.10 compatibility of new modules."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from statewalk import context as context_module
from statewalk import errors as errors_module
from statewalk.errors import (
    ConflictError,
    ContextRestoreError,
    ContextVersionError,
    DefinitionMismatchError,
    InvalidMachineError,
    InvalidResumeInputError,
    InvalidRunIdError,
    LeaseLostError,
    MaxStepsExceeded,
    RunAlreadyExistsError,
    RunBusyError,
    RunNotFoundError,
    RunNotResumableError,
    StatewalkError,
    StoreError,
)

_ALL_ERRORS: list[type[StatewalkError]] = [
    InvalidMachineError,
    InvalidRunIdError,
    RunAlreadyExistsError,
    RunNotFoundError,
    RunNotResumableError,
    RunBusyError,
    LeaseLostError,
    DefinitionMismatchError,
    ContextVersionError,
    ContextRestoreError,
    InvalidResumeInputError,
    StoreError,
    ConflictError,
    MaxStepsExceeded,
]

_SRC_FILES = [
    Path(errors_module.__file__),
    Path(context_module.__file__),
]


@pytest.mark.parametrize("exc_type", _ALL_ERRORS, ids=lambda t: t.__name__)
def test_every_error_derives_from_statewalk_error(exc_type: type[Exception]) -> None:
    assert issubclass(exc_type, StatewalkError)
    assert issubclass(exc_type, Exception)


def test_statewalk_error_is_base_exception_class() -> None:
    assert StatewalkError.__bases__ == (Exception,)


def test_max_steps_exceeded_subclasses_statewalk_error() -> None:
    assert issubclass(MaxStepsExceeded, StatewalkError)


def test_conflict_error_subclasses_statewalk_error() -> None:
    assert issubclass(ConflictError, StatewalkError)


@pytest.mark.parametrize("exc_type", _ALL_ERRORS, ids=lambda t: t.__name__)
def test_error_message_round_trips(exc_type: type[Exception]) -> None:
    err = exc_type("something went wrong")
    assert str(err) == "something went wrong"
    assert exc_type.__doc__


def test_errors_can_be_caught_by_base_class() -> None:
    with pytest.raises(StatewalkError):
        raise RunNotFoundError("run-0001")


def test_all_exports_are_defined() -> None:
    for name in errors_module.__all__:
        assert hasattr(errors_module, name), name


def test_sources_use_python_310_syntax() -> None:
    for path in _SRC_FILES:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 10))


@pytest.mark.parametrize("path", _SRC_FILES, ids=lambda p: p.name)
def test_sources_avoid_post_310_stdlib(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for forbidden in ("StrEnum", "datetime.UTC", "typing.Self", "tomllib", "pickle"):
        assert forbidden not in text, f"{forbidden} found in {path.name}"


def test_error_classes_are_defined_in_errors_module() -> None:
    for exc_type in _ALL_ERRORS:
        assert exc_type.__module__ == errors_module.__name__
        assert inspect.isclass(exc_type)
