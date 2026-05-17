# AVLGMath Publishing Guide

## Prepare Your Package

### 1. Update Version
Edit `setup.py`, `setup.cfg`, and `pyproject.toml`:
```python
version="1.0.1"  # Increment version number
```

### 2. Update CHANGELOG
Add release notes to document changes.

### 3. Run Tests
```bash
pytest tests/ -v
```

### 4. Format Code
```bash
black avlgmath/
flake8 avlgmath/
```

## Build Distribution Packages

```bash
# Install build tools
pip install build twine

# Build packages
python -m build

# This creates:
# - dist/avlgmath-1.0.1-py3-none-any.whl
# - dist/avlgmath-1.0.1.tar.gz
```

## Validate Packages

```bash
twine check dist/*
```

## Upload to PyPI

### First Time Setup

1. Create PyPI account at https://pypi.org/account/register/
2. Generate API token at https://pypi.org/manage/account/
3. Create `~/.pypirc`:
```ini
[distutils]
index-servers =
    pypi

[pypi]
repository = https://upload.pypi.org/legacy/
username = __token__
password = pypi-AgEIcHlwaS5vcmc...  # Your token
```

### Upload to PyPI

```bash
# Upload package
twine upload dist/*

# Verify at https://pypi.org/project/avlgmath/
```

### Test PyPI (Optional)

```bash
# Upload to test PyPI first
twine upload --repository testpypi dist/*

# Install from test PyPI
pip install --index-url https://test.pypi.org/simple/ avlgmath
```

## Post-Release

1. Create GitHub release with tag matching version
2. Upload source and wheel to release
3. Update documentation

## Version Numbering

Follow Semantic Versioning (MAJOR.MINOR.PATCH):
- MAJOR: Breaking changes
- MINOR: New features (backward compatible)
- PATCH: Bug fixes

Example progression:
- 1.0.0 → 1.0.1 (patch)
- 1.0.1 → 1.1.0 (minor)
- 1.1.0 → 2.0.0 (major)

## Installing from PyPI

After publishing:

```bash
pip install avlgmath
```

## Quick Start After Installation

```python
import numpy as np
from avlgmath import nfd_interpolate, jacobi_iter

# Interpolation
X = np.array([0, 1, 2, 3])
Y = np.array([1, 2, 5, 10])
y = nfd_interpolate(X, Y, 1.5)

# Linear systems
A = np.array([[4, -1], [-1, 3]], dtype=float)
b = np.array([7, 5], dtype=float)
result = jacobi_iter(A, b, n=20)
print(result['solution'])
```
