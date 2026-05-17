# AVLGMath Contributing Guide

## Getting Started

1. Fork the repository
2. Clone your fork
3. Create a virtual environment
4. Install development dependencies

```bash
git clone https://github.com/Aditya97-gif/avlgmath.git
cd avlgmath
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Development Setup

```bash
# Install in development mode
pip install -e .

# Run tests
pytest tests/

# Run linting
black avlgmath/
flake8 avlgmath/
mypy avlgmath/
```

## Code Style

- Use Black for formatting
- Follow PEP 8 guidelines
- Add docstrings to all functions
- Write type hints where possible

## Testing

All new features must include tests. Run tests with:

```bash
pytest tests/ -v
```

## Pull Request Process

1. Create a new branch for your feature
2. Write tests for your changes
3. Ensure all tests pass
4. Format code with black
5. Submit a pull request with description

## Reporting Issues

Use GitHub Issues for:
- Bug reports
- Feature requests
- Documentation improvements

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
