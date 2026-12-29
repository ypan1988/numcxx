# NumCxx

[![CI](https://github.com/ypan1988/numcxx/actions/workflows/ci.yml/badge.svg)](https://github.com/ypan1988/numcxx/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/ypan1988/numcxx/actions/workflows/benchmark.yml/badge.svg)](https://github.com/ypan1988/numcxx/actions/workflows/benchmark.yml)
[![Code Coverage](https://codecov.io/gh/ypan1988/numcxx/branch/main/graph/badge.svg)](https://codecov.io/gh/ypan1988/numcxx)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://isocpp.org/std/the-standard)
[![License](https://img.shields.io/badge/License-Apache%202.0%20WITH%20LLVM--exception-blue.svg)](https://llvm.org/LICENSE.txt)

NumCxx is a compact C++20 numerical array library with the expression-oriented
style of `std::valarray`, redesigned for multidimensional arrays. It provides
dense owning arrays and non-owning views with NumPy-style basic slicing,
advanced fancy indexing, advanced boolean indexing, element-wise expressions,
and whole-array reductions.

NumCxx is a single-header library built on `mdspan`, `mdarray`, and
`submdspan`, designed as a native C++ alternative for NumPy-style array
programming.

> NumCxx is in pre-v0.1 development and API review.

## Quick Start

```cpp
#include <numcxx.h>
#include <iostream>

int main()
{
    using namespace numcxx;

    dmat A = {{1.0, 2.0, 3.0},
              {4.0, 5.0, 6.0}};

    auto row = A(1, full_extent);
    row += 10.0;

    dmat B = A + 1.0;
    dvec selected = A[A > 10.0];

    std::cout << B(1, 2) << '\n'; // 17
    std::cout << selected.sum() << '\n'; // 45

    return 0;
}
```

The complete quick-tour source is available in
[examples/example.cpp](examples/example.cpp).

NumCxx is header-only. A CMake project can consume it with:

```cmake
add_subdirectory(numcxx)
target_link_libraries(my_target PRIVATE numcxx::numcxx)
```

For an installed copy:

```cmake
find_package(numcxx CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE numcxx::numcxx)
```

Row-major layout is the default. To select column-major layout, configure
CMake with `-DNUMCXX_DEFAULT_LAYOUT_LEFT=ON`.

## v0.1

The v0.1 API includes:

- Dynamic and fixed-size arrays
- Row-major and column-major storage
- Basic slicing and native `submdspan` selectors
- Advanced fancy indexing (`indirect_view`) and advanced boolean indexing
  (`mask_view`)
- Element-wise arithmetic, comparisons, operators, and functions
- Lazy expressions and explicit `.eval()`
- Whole-array `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`,
  `argmax`, `any`, and `all`
- Checked indexing and public input validation

Axis-based reductions, broadcasting, matrix linear algebra, random generation,
array creation helpers, and formatted output are not part of v0.1. Work on later
releases is developed in `feature/*` branches.

## Building and Testing

NumCxx requires C++20. Configure and build a local test suite with CMake:

```sh
cmake -S . -B build -DNUMCXX_ENABLE_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Tests use GoogleTest and are downloaded automatically through CMake
`FetchContent`.

## Documentation

- [API reference](docs/API.md)
- [Documentation index](docs/index.md)

## License

NumCxx is distributed under the Apache License 2.0 with LLVM exceptions.
See [LICENSE.txt](LICENSE.txt).
