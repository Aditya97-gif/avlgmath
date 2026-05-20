from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="avlgmath",
    version="1.0.0",
    author="Aditya Prakash Pathak",
    author_email="adityapathak9702@gmail.com",
    description="Advanced Vector & Linear Algebra / Numerical Methods Library",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Aditya97-gif/avlgmath",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Education",
        "Topic :: Education",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "pandas>=1.3",
        "scipy>=1.7",
    ],
    extras_require={
        "dev": ["pytest>=6.0", "black", "flake8", "mypy"],
        "sympy": ["sympy>=1.9"],
    },
    keywords="linear-algebra numerical-methods interpolation matrix-operations integration eigenvalues",
    project_urls={
        "Bug Reports": "https://github.com/Aditya97-gif/avlgmath/issues",
        "Source": "https://github.com/Aditya97-gif/avlgmath",
        "Documentation": "https://github.com/Aditya97-gif/avlgmath/wiki",
    },
)
