from src.info import CLASS_INFO
from src.predict import CLASS_NAMES


def test_every_class_has_plain_language_info():
    assert set(CLASS_NAMES) == set(CLASS_INFO)