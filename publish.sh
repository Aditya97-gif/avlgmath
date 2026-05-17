#!/bin/bash
# Build and upload to PyPI

# Build distribution packages
python -m build

# Validate packages
twine check dist/*

# Upload to PyPI (requires credentials)
# For test PyPI:
# twine upload --repository testpypi dist/*

# For production PyPI:
# twine upload dist/*

echo "Build complete! Packages ready in dist/"
