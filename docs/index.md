# NumCxx

NumCxx is a compact C++20 numerical array library, redesigning the
expression-oriented `std::valarray` model for multidimensional arrays and
NumPy-style indexing. It provides dense owning arrays, non-owning views, and
element-wise expressions.

NumCxx is built on the `mdspan`, `mdarray`, and `submdspan` model. These provide
layout control and non-owning views. You do not need to know those types to use
NumCxx, but they explain why a whole axis is written as `full_extent`, why some
selectors share names with `submdspan` selectors, and why a const view can still
modify its elements. The [Documentation](API.md) describes the user-facing
behavior.

Start with the [quick tour](API.md#quick-tour), then use the table of contents to
jump to the array types, indexing, expressions, or reductions you need.

!!! note "Version 0.1"
    NumCxx is under active development. The API reference describes the
    v0.1 surface.
