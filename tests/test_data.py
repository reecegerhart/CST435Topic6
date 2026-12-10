"""Dataset prep: cleaning, reproducible stratified split, and NO leakage."""
import pytest

from shared.data import (check_no_leakage, class_balance, clean_text, dedup_key, stratified_split,
                         text_sha256)


def test_clean_text():
    assert clean_text("Stocks &lt;rise&gt; \\ see http://x.com/a  now") == "Stocks <rise> see now"


def test_split_is_reproducible_and_stratified():
    labels = [i % 4 for i in range(800)]
    fr = {"train": 0.7, "val": 0.15, "test": 0.15}
    a, b = stratified_split(labels, fr, 42), stratified_split(labels, fr, 42)
    assert a == b
    assert a != stratified_split(labels, fr, 7)
    bal = class_balance(labels, a, ["a", "b", "c", "d"])
    assert all(bal["train"][k] == 140 for k in "abcd") and all(bal["test"][k] == 30 for k in "abcd")


def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValueError):
        stratified_split([0, 1], {"train": 0.5, "test": 0.4}, 0)


def test_leakage_check_catches_cross_split_duplicates():
    with pytest.raises(AssertionError):
        check_no_leakage(["Hello World!", "hello   world"], ["train", "test"])
    check_no_leakage(["one", "two"], ["train", "test"])


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Hello, World!") == dedup_key("hello world")


def test_salted_hash_differs_and_hides_text():
    assert text_sha256("abc") != text_sha256("abc", salt="s")
    assert "abc" not in text_sha256("abc")
