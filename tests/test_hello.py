pytest.ini
[pytest]
addopts = -v

requirements.txt
pytest

tests/test_hello.py
def test_hello():
    assert 1 + 1 == 2