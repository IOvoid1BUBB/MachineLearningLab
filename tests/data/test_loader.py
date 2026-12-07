import pytest

from src.data.loader import EXPECTED_RAW_SHA256, sha256_file, verify_raw_checksum


def test_sha256_file_is_stable(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"carvalueai-data-test\n")
    first = sha256_file(path)
    second = sha256_file(path)
    assert first == second
    assert len(first) == 64


def test_verify_raw_checksum_rejects_mismatch(tmp_path):
    path = tmp_path / "Car_Prices_Poland_Kaggle.csv"
    path.write_text("mark,model\nBMW,3 Series\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_raw_checksum(path, expected=EXPECTED_RAW_SHA256)


def test_verify_raw_checksum_missing_file(tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        verify_raw_checksum(missing)
