import pytest

from spectrum.file_tools import list_files, read_file


def test_lists_only_the_task_files():
    assert list_files() == ["discount_policy.md", "orders.csv"]


def test_reads_a_file():
    assert read_file("orders.csv").startswith("order_id,")


@pytest.mark.parametrize("name", ["../spectrum/common.py", "/etc/passwd", "../../README.md"])
def test_cannot_escape_the_workspace(name):
    # The answer key lives in spectrum/common.py: reading it would be cheating.
    with pytest.raises(ValueError, match="outside"):
        read_file(name)


def test_missing_file_error_lists_available_files():
    with pytest.raises(FileNotFoundError, match="orders.csv"):
        read_file("nope.txt")
