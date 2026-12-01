# Matrix Multiplication — Big Data Individual Assignments

Empirical study of the performance and scalability of dense matrix
multiplication, developed in four assignments for the Big Data course
(Grado en Ciencia e Ingeniería de Datos, ULPGC, 2026–2027).

| Assignment | Topic | Folder |
|---|---|---|
| 1 | Basic matrix multiplication in Python, Java and C | [`assignment1/`](assignment1/) |
| 2 | Optimised approaches and sparse matrices | [`assignment2/`](assignment2/) |
| 3 | Parallel matrix multiplication | *(not submitted; an OpenMP version is included in Assignment 4)* |
| 4 | Distributed matrix multiplication (Dask) vs parallel (OpenMP) | [`assignment4/`](assignment4/) |

Each assignment folder is self-contained and has its own README with the exact
commands to reproduce the experiments.

## Requirements

- Python 3.10+ with the packages in `requirements.txt` (`pip install -r requirements.txt`)
- Java JDK 17+ (`javac` and `java` on the PATH)
- GCC with OpenMP (on Windows, e.g. WinLibs/MinGW-w64)

## Author

Javier Fernández Muñoz