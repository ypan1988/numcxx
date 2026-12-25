# NumCxx

NumCxx is a compact C++20 library for dense numerical arrays. Its
expression-oriented style is close to `std::valarray`, extended to
multidimensional arrays with NumPy-style slicing and fancy indexing. Operations
are element-wise: NumCxx is an array library, not a linear-algebra library.

NumCxx is built on the `mdspan`, `mdarray`, and `submdspan` model. These give it
clear layout control, non-owning views, and a small, uniform set of index
selectors. You do not need to know those types before using NumCxx; the
[API reference](API.md) explains the user-facing behavior directly.

Start with the [quick tour](API.md#quick-tour), then use the table of contents to
jump to the array types, indexing, expressions, or reductions you need.

!!! note "Version 0.1"
    NumCxx is under active development. The API reference describes the
    v0.1 surface; older drafts mentioning `at()` or `ix(...)` predate it.
