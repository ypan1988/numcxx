# API Documentation for NumCxx 0.1

## Using this reference

- NumPy users: see the
  [NumPy-to-NumCxx syntax conversion](#numpy-to-numcxx-syntax-conversion).
- First-time users: start with the [quick tour](#quick-tour), then look up
  individual entries below.

<a id="overview"></a>
## Overview

- [`ndarray` class and type aliases](#array-types-and-views)
- [Slice specifiers, views and value expressions](#selectors-and-views)
- [Indexing and slicing](#indexing-and-slicing)
- [Member functions and operations](#member-functions-and-operations)
- [Element-wise functions](#element-wise-functions)
- [Miscellaneous](#miscellaneous)

<a id="array-types-and-views"></a>
### `ndarray` class and type aliases

| Entry | Description |
|---|---|
| [`ndarray`](#ndarray) | dense, owning N-dimensional array |
| [`vec` / `mat` / `cube`](#dynamic-aliases) | rank-1, rank-2 and rank-3 aliases of `ndarray` with runtime extents (using `dextents`) |
| [`vec_fixed` / `mat_fixed` / `cube_fixed`](#fixed-size-aliases) | rank-1, rank-2 and rank-3 aliases of `ndarray` with compile-time extents (using `extents` with all extents static) |
| Interoperability with other libraries | [`.data()`](#data) and [`.to_mdspan()`](#to-mdspan) provide access to owning arrays for pointer-based and mdspan-based code, respectively |
| [Operators](#operators) | element-wise arithmetic, comparisons, logical operations, and compound assignment |

<a id="selectors-and-views"></a>
### Slice specifiers, views and value expressions

| Entry | Description |
|---|---|
| [`slice`](#slice) | NumPy-style slice specifier used by basic slicing and advanced fancy indexing |
| [`submdspan` native selectors](#native-selectors) | Native axis selectors from `submdspan`, supported in basic slicing and advanced fancy indexing |
| [`gslice_view` / `indirect_view` / `mask_view`](#view-classes) | Non-owning views produced by basic slicing, advanced fancy indexing and boolean-mask indexing, respectively |
| [Value expressions](#value-expressions) | Lazy element-wise computations on arrays, views and other expressions |
| [Materializing views and expressions](#eval) | `.eval()` creates an independent owning array |

<a id="indexing-and-slicing"></a>
### Indexing and slicing

| Entry | Description |
|---|---|
| [element access](#element-access) | `()` (multi-index); `[]` (rank-1 in C++20; multi-index since C++23); `flat()` and `flat_unchecked()` |
| [basic slicing](#slicing) | NumPy-style `slice` and [`submdspan` native selectors](#native-selectors); produces a `gslice_view` |
| [advanced fancy indexing](#fancy-indexing) | one or more `uvec` index vectors, optionally combined with basic-slicing specifiers; produces an `indirect_view` |
| [advanced boolean indexing](#mask-indexing) | boolean expressions or byte masks; produces a `mask_view` |
| [composing views](#composing-views)|Apply further selections to existing views |

<a id="member-functions-and-operations"></a>
### Member functions and operations

| Entry | Description |
|---|---|
| [Array attributes](#array-attributes) | Rank, extents, size, strides and empty-state queries |
| [Element-wise expressions](#expressions) | Element-wise operators, functions and assignment |
| [Reductions](#reductions) | Whole-array numerical and logical reductions |

<a id="element-wise-functions-overview"></a>
### Element-wise functions

| Entry | Description |
|---|---|
| [Mathematical functions](#mathematical-functions) | Element-wise magnitude, exponential, logarithmic and square-root functions |
| [Complex-number functions](#complex-number-functions) | Complex conjugation, real and imaginary components, and phase angles |
| [Trigonometric functions](#trigonometric-functions) | Element-wise trigonometric and inverse trigonometric functions |
| [Hyperbolic functions](#hyperbolic-functions) | Element-wise hyperbolic functions |
| [Binary functions](#binary-functions) | Element-wise operations accepting two operands |

<a id="miscellaneous"></a>
### Miscellaneous

| Entry | Description |
|---|---|
| [memory layout](#layout) | row-major, column-major, and the default layout |
| [lifetime and assignment](#lifetime) | view ownership rules and write-through assignment |
| [owning-array interop](#low-level) | `ndarray` data pointers, mdspan conversion, and iterators |
| [errors](#errors) | exception behavior and configuration |
| [NumPy-to-NumCxx syntax conversion](#numpy-to-numcxx-syntax-conversion) | common NumPy expressions and v0.1 equivalents |
| [quick tour](#quick-tour) | short executable NumCxx example |

## `ndarray` class and type aliases

<a id="ndarray"></a>
### `ndarray<T, Extents, LayoutPolicy>`

Dense, owning multidimensional array backed by `mdarray`. Each `ndarray` owns contiguous storage and manages its lifetime automatically.

| Template parameter | Meaning |
|---|---|
| `T` | Element type |
| `Extents` | Rank and dimensions: `dextents<Rank>` for fully dynamic extents, or `extents<Dims...>` for static or mixed extents |
| `LayoutPolicy` | Memory layout: `layout_right` (row-major, C-style) or `layout_left` (column-major, Fortran-style); defaults to [`default_layout`](#layout) |

The aliases `vec`, `mat`, and `cube` provide rank-1, rank-2, and rank-3 arrays
with runtime extents, while `vec_fixed`, `mat_fixed`, and `cube_fixed` provide
corresponding arrays with compile-time extents; see [dynamic aliases](#dynamic-aliases)
and [fixed-size aliases](#fixed-size-aliases).

**Constructors:**

| Form | Meaning |
|---|---|
| `ndarray()` | Default construction; dynamic extents are zero, while static extents retain their compile-time values |
| `ndarray(dynamic_extents...)` | Construct an array with the specified runtime extents |
| `ndarray({{...}, {...}})` | Construct an array from a nested initializer list |
| `ndarray(expr)` | Construct an owning array from a view or value expression |
| `ndarray(const ndarray&)` | Deep copy |
| `ndarray(ndarray&&)` | Move construction |

An existing array can be filled by assigning a scalar (e.g., `A = 0.0`). Assignment from a view or value expression requires matching shapes. Assignment from another `ndarray` of the same type uses ordinary copy or move assignment.

Nested initializer lists are interpreted in logical axis order, independently of the physical memory layout. The outermost list corresponds to axis 0, the next level to axis 1, and so on. Jagged or empty initializer lists are rejected with `std::invalid_argument`. For arrays with compile-time extents, the initializer list must also match the specified shape.

**Examples:**

```cpp
dvec v(5);                         // Dynamic 1D array
dmat A(2, 3);                      // Dynamic 2D array
A = 0.0;                           // Fill existing elements

imat22 M = {{1, 2}, {3, 4}};       // Fixed-size 2x2 matrix
dmat B = {{1, 2, 3}, {4, 5, 6}};  // Nested initializer list

dmat C = 2.0 * A + B;              // Owning result of an expression
dvec row_copy = A(1, full_extent); // Owning copy of a view
dmat D = A;                        // Deep copy
dmat E = std::move(A);             // Move construction
```

**See also:** [dynamic aliases](#dynamic-aliases), [fixed-size aliases](#fixed-size-aliases), [memory layout](#layout), [lifetime and assignment](#lifetime).

<a id="dynamic-aliases"></a>
### `vec`, `mat`, and `cube`

Dynamic aliases use runtime extents (`dextents`):

| Type | Equivalent |
|---|---|
| `vec<T>` | `ndarray<T, dextents<1>, default_layout>` |
| `mat<T>` | `ndarray<T, dextents<2>, default_layout>` |
| `cube<T>` | `ndarray<T, dextents<3>, default_layout>` |

`vec<T>` is a general rank-1 array, independent of row-major or column-major layout. There is no distinction between row and column vectors.

The following dynamic element-type aliases are defined:

| Element type | Vector | Matrix | Cube |
|---|---|---|---|
| `unsigned char` | `bvec` | `bmat` | `bcube` |
| `index_type` (signed) | `ivec` | `imat` | `icube` |
| `size_type` (unsigned) | `uvec` | `umat` | `ucube` |
| `float` | `fvec` | `fmat` | `fcube` |
| `double` | `dvec` | `dmat` | `dcube` |
| `std::complex<float>` | `cx_fvec` | `cx_fmat` | `cx_fcube` |
| `std::complex<double>` | `cx_dvec` | `cx_dmat` | `cx_dcube` |

`size_type` is `std::size_t` by default and `index_type` is `std::ptrdiff_t`.
The `b*` aliases use `unsigned char` to represent logical values: zero is false and nonzero is true. These arrays can also be used as boolean masks.

<a id="fixed-size-aliases"></a>
### `vec_fixed`, `mat_fixed`, and `cube_fixed`

Fixed-size aliases use compile-time extents (`extents` with all dimensions static):

| Type | Equivalent |
|---|---|
| `vec_fixed<T, N>` | `ndarray<T, extents<N>, default_layout>` |
| `mat_fixed<T, M, N>` | `ndarray<T, extents<M, N>, default_layout>` |
| `cube_fixed<T, M, N, K>` | `ndarray<T, extents<M, N, K>, default_layout>` |

These templates accept arbitrary compile-time extents. The following typed convenience aliases are also provided:

| Element type | Vector | Matrix | Cube |
|---|---|---|---|
| `float` | `fvec2`, `fvec3`, `fvec4` | `fmat22`, `fmat33`, `fmat44` | `fcube222`, `fcube333`, `fcube444` |
| `double` | `dvec2`, `dvec3`, `dvec4` | `dmat22`, `dmat33`, `dmat44` | `dcube222`, `dcube333`, `dcube444` |
| `index_type` | `ivec2`, `ivec3`, `ivec4` | `imat22`, `imat33`, `imat44` | `icube222`, `icube333`, `icube444` |
| `size_type` | `uvec2`, `uvec3`, `uvec4` | `umat22`, `umat33`, `umat44` | `ucube222`, `ucube333`, `ucube444` |
| `std::complex<float>` | `cx_fvec2`, `cx_fvec3`, `cx_fvec4` | `cx_fmat22`, `cx_fmat33`, `cx_fmat44` | `cx_fcube222`, `cx_fcube333`, `cx_fcube444` |
| `std::complex<double>` | `cx_dvec2`, `cx_dvec3`, `cx_dvec4` | `cx_dmat22`, `cx_dmat33`, `cx_dmat44` | `cx_dcube222`, `cx_dcube333`, `cx_dcube444` |

The suffix specifies the compile-time extents: a single digit for vectors, two digits for square matrices, and three digits for cubes. For example, `dvec3` has extent `(3)`, `fmat22` has extents `(2, 2)`, and `ucube333` has extents `(3, 3, 3)`.

**See also:** [ndarray](#ndarray), [dynamic aliases](#dynamic-aliases), [memory layout](#layout).

<a id="data"></a>
### `.data()`

`.data()` returns a pointer to an `ndarray`'s contiguous storage, enabling
interoperability with pointer-based libraries such as BLAS and LAPACK. The pointer
does not own the storage, and the physical element order depends on the array's
layout.

**See also:** [`.to_mdspan()`](#to-mdspan), [memory layout](#layout),
[owning-array interop](#low-level).

<a id="to-mdspan"></a>
### `.to_mdspan()`

`.to_mdspan()` returns a non-owning `mdspan` representation of an `ndarray`,
enabling interoperability with `mdspan`-based code. The result references the
original array's storage without copying it and preserves the array's extents
and layout.

This interface is not provided by view classes.

**See also:** [`.data()`](#data), [lifetime and assignment](#lifetime),
[owning-array interop](#low-level).

<a id="operators"></a>
### Operators

Operators work element by element on arrays, views, and expressions.
Binary operators also accept a scalar on either side. For example, `A + B`
adds corresponding elements, and `2.0 * A` multiplies each element of `A` by
2. The `*` operator is element-wise multiplication, not matrix multiplication.

| Operators | Description |
|---|---|
| `+`, `-`, `*`, `/` | Element-wise addition, subtraction, multiplication, and division |
| `%` | Element-wise remainder (for integral element types) |
| `&`, `\|`, `^`, `<<`, `>>` | Element-wise bitwise operations (for integral element types) |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | Compare corresponding elements |
| `&&`, `\|\|` | Apply logical AND or OR to corresponding elements |
| Unary `+`, `-`, `~`, `!` | Apply unary plus, negation, bitwise complement, or logical NOT |
| `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `\|=`, `^=`, `<<=`, `>>=` | Assignment and element-wise compound assignment |

Element-wise operations between arrays, views, or expressions require matching
shapes: the same rank and extent along every axis. Scalar operands are applied
to every element. Broadcasting between non-scalar operands is not supported. A
shape mismatch is checked when the expression is formed or assigned and throws
`std::invalid_argument`.

For binary operations, operands with different element types use a common type
when one is available, and the operation must be valid for that type.
Arithmetic, remainder, and bitwise operations return that common type;
comparisons and logical operations produce `bool` values. For example, an
integer array combined with a `double` scalar produces `double` arithmetic
results. Remainder and bitwise operators still require element types for which
those operations are valid.

Comparisons and logical operations produce lazy expressions whose elements
have type `bool`; logical NOT (`!`) does too. You can use a comparison expression
as a boolean mask, for example `A[A > 0.0]`. Relational comparisons on complex
values order the real parts first, then the imaginary parts. For floating-point
values, exact equality tests exact equality; use it when that is the comparison
you intend.

Element-wise operators produce lazy expressions. Their values are calculated
when read, reduced, or assigned to an array or view. An expression such as
`A + B * C` does not create an owning array for each intermediate result.
Assigning it to a new array creates an owning result; assigning it to an existing
array or view writes into that destination. Expressions refer to their input
arrays and views, so keep those operands alive and do not reassign, move, or
reallocate them before evaluation. See [element-wise expressions](#expressions)
for lifetime details and [aliasing and explicit evaluation](#aliasing) for
overlapping assignments.

```cpp
dmat A = {{1, 2}, {3, 4}};
dmat B = {{5, 6}, {7, 8}};
dmat C = {{1, 2}, {3, 4}};

auto scaled = 2.0 * A;                    // lazy expression
dmat elementwise_product = A * B;         // element-wise multiplication
dmat result = A + B * C;                  // owning array
result += A;                              // update result in place
auto positive = result > 0.0;             // bool-valued expression
auto selected = result[positive];         // write-through mask view
```

**See also:** [`ndarray`](#ndarray), [element-wise expressions](#expressions),
[aliasing and explicit evaluation](#aliasing), [advanced boolean indexing](#mask-indexing),
[reductions](#reductions).

## Slice specifiers, views and value expressions

<a id="slice"></a>
### `slice`

NumPy-style slice specifier used in basic slicing and advanced fancy indexing.

```cpp
slice(start, stop, step = 1)
```

The interval is half-open: `start` is included and `stop` is excluded. `step` defaults to 1. Omitted `start` or `stop` values can be written as `{}` or `std::nullopt`. `slice` supports general basic slicing without requiring `submdspan` native selectors.

| Form | Meaning |
|---|---|
| `slice{}` | whole dimension |
| `slice{1, 5}` | elements 1, 2, 3, 4 |
| `slice{0, 10, 2}` | elements 0, 2, 4, 6, 8 |
| `slice{-3, {}}` | the last three elements |
| `slice{{}, 5}` | from the beginning up to, but not including, 5 |
| `slice{2, {}}` | from element 2 to the end |
| `slice{{}, {}, 2}` | every second element |
| `slice{{}, {}, -1}` | whole dimension in reverse |

Positive steps follow NumPy clipping rules. Negative steps follow
NumPy's reverse-slice rules and select in reverse order. A zero step is invalid
and throws `std::invalid_argument` when the slice is applied.

For example, `slice{8, 2, -2}` selects indices 8, 6, and 4, while `slice{2, 8, -2}` produces an empty selection because the negative step moves away from the exclusive stop boundary. For negative steps, an omitted `stop` (`{}`) represents the position before the first element, whereas an explicit negative `stop` is normalized relative to the dimension's length. Thus, `slice{{}, {}, -1}` reverses the entire dimension, while `slice{{}, -1, -1}` produces an empty selection.

**Examples:**

```cpp
auto reversed_rows = A(slice{{}, {}, -1}, full_extent);
auto reversed_cols = A(full_extent, slice{{}, {}, -1});
auto every_other   = A(slice{0, 4}, slice{0, 5, 2});
```

**See also:** [native selectors](#native-selectors), [basic slicing](#slicing), [advanced fancy indexing](#fancy-indexing), [errors](#errors).

<a id="native-selectors"></a>
### Native selectors from `submdspan`

The following `submdspan` native selectors are supported in basic slicing and advanced fancy indexing, in addition to `slice`:

| Selector | Meaning |
|---|---|
| scalar integer (including integral constants) | Select one element and remove the corresponding axis |
| `full_extent` | Select the complete axis |
| pair-like value | Two-element forward range; supported types include `std::pair`, `std::array<T, 2>`, `std::tuple<T, U>`, and other tuple-protocol types |
| `extent_slice{offset, count, stride}` | Select `count` elements starting at `offset`, with stride `stride` |
| `range_slice{first, last, stride}` | Select elements in the half-open range `[first, last)`, with stride `stride` |

For valid forward selections, native range selectors have equivalent `slice` expressions:

| Native selector | Equivalent `slice` |
|---|---|
| `full_extent` | `slice{}` |
| `std::pair{1, 4}` | `slice{1, 4}` |
| `extent_slice{1, 3, 2}` | `slice{1, 6, 2}` |
| `range_slice{1, 5, 2}` | `slice{1, 5, 2}` |

Native range selectors use strict validation. Unlike `slice`, they do not clamp out-of-range boundaries or support reverse traversal. Negative bounds, zero or negative strides, reversed ranges, and out-of-bounds selections throw `std::invalid_argument`.

`bool` is not accepted as a scalar index; booleans are reserved for masks and boolean expressions.

**See also:** [slice](#slice), [basic slicing](#slicing), [advanced fancy indexing](#fancy-indexing).

<a id="view-classes"></a>
### View classes

Indexing and slicing produce non-owning views that reference elements of an existing array without copying them.

| View | Selection | Example | Result |
|---|---|---|---|
| [`gslice_view`](#slicing) | Basic slicing | `A(slice{1, 3}, full_extent)` | N-dimensional view |
| [`indirect_view`](#fancy-indexing) | Advanced fancy indexing | `A(uvec{3, 1}, full_extent)` | N-dimensional view |
| [`mask_view`](#mask-indexing) | Boolean-mask indexing | `A[A > 0]` | One-dimensional view |

Views support element access and write-through assignment. They participate in
element-wise expressions and reductions. Their lifetime and aliasing behavior
follow the rules documented in [lifetime and assignment](#lifetime).

Views use an extended `mdspan`-based indexing model that supports negative
strides, reverse slicing, and indirect or boolean indexing. These capabilities
go beyond the standard `std::mdspan` layouts, so views do not expose a general
`to_mdspan()` conversion.

**See also:** [basic slicing](#slicing), [advanced fancy indexing](#fancy-indexing), [advanced boolean indexing](#mask-indexing), [lifetime and assignment](#lifetime).

<a id="value-expressions"></a>
### Value expressions

Element-wise operations on arrays, views and other expressions produce lazy
value expressions. Their elements are calculated when the expression is
accessed, assigned or reduced. Intermediate owning arrays are not created
automatically.

Unlike views, value expressions represent computed values rather than references
to existing array elements. They depend on their operands remaining valid until
the expression is evaluated:

```cpp
dmat A = {{1, 2}, {3, 4}};
dmat B = {{5, 6}, {7, 8}};

auto expr = 2.0 * A + B; // Lazy value expression
dmat C = expr;          // Independent owning array
```

**See also:** [Operators](#operators), [element-wise expressions](#expressions),
[materializing views and expressions with `.eval()`](#eval),
[lifetime and assignment](#lifetime).

<a id="eval"></a>
### Materializing views and expressions with `.eval()`

`.eval()` evaluates a view or value expression and creates a new owning
`ndarray` with independent storage. Modifying the resulting array does not modify
the original elements. Materialization is useful when independent storage is
required:

```cpp
dmat A(4, 3);
auto view = A(slice{1, 3}, full_extent);
auto copy = view.eval(); // Independent owning array
```

An `ndarray` can also be constructed directly from a compatible view or value
expression; see [`ndarray`](#ndarray). Normal view operations do not require
materialization: views can be accessed, modified, and used in element-wise
expressions directly.

When interoperability with `std::mdspan` is required, materialize the view into
an owning `ndarray`, then use its [`to_mdspan()`](#low-level) interface.

**See also:** [`ndarray`](#ndarray), [view classes](#view-classes),
[element-wise expressions](#expressions), [lifetime and assignment](#lifetime).

## Indexing and slicing

<a id="element-access"></a>
### Element access

Element access is available on `ndarray` and all view types.

| Form | Meaning | Checked | Negative indices |
|---|---|---|---|
| `A(i, j, ...)` | Multidimensional element access | Yes | Yes |
| `A[i, j, ...]` (C++23) or `A[i]` (rank-1) | Direct element access | No | No |
| `A.flat(i)` | Logical flattened element access | Yes | Yes |
| `A.flat_unchecked(i)` | Unchecked logical flattened access | No | No |

Indexing is zero-based. Negative indices count from the end of the corresponding axis:

```cpp
A(1, 2) = 7.0;
double x = A(-1, -1); // Last element along each axis
```

When fewer scalar indices than the array's rank are supplied, the remaining axes are selected in full and the result is a view:

```cpp
auto row   = A(1);    // Select row 1
auto plane = cube(2); // Select plane 2
```

`flat()` and `flat_unchecked()` access elements in logical `default_layout` order, regardless of physical storage layout or view mappings.

**See also:** [basic slicing](#slicing), [advanced fancy indexing](#fancy-indexing), [advanced boolean indexing](#mask-indexing), [errors](#errors).

<a id="slicing"></a>
### Basic slicing (`gslice_view`)

Basic slicing selects elements along one or more axes using `slice`, `submdspan` native selectors, or scalar indices. The result is a non-owning `gslice_view`.

**Examples:**

```cpp
dmat A(4, 5);

auto rows = A(slice{1, 3}, full_extent);    // Rows 1 and 2; shape (2, 5)
auto cols = A(full_extent, slice{0, 5, 2}); // Columns 0, 2, and 4
auto row  = A(1, full_extent);              // Row 1; shape (5)
```

`full_extent` selects an entire axis, like `slice{}`. Omitted trailing selectors also default to `full_extent`. A scalar index removes the corresponding axis.

Basic slicing can also use the `gslice(...)` wrapper with `operator[]`:

```cpp
auto rows = A[gslice(slice{1, 3}, full_extent)];
```

This is equivalent to `A(slice{1, 3}, full_extent)`. For a single slice, the shorter form `A[slice{...}]` is also supported.

**See also:** [slice](#slice), [native selectors](#native-selectors), [composing views](#composing-views).

<a id="fancy-indexing"></a>
### Advanced fancy indexing (`indirect_view`)

Advanced fancy indexing selects elements along one or more axes using unsigned integer index vectors (`uvec`). The result is a non-owning `indirect_view`.

**Examples:**

```cpp
imat A(4, 5);

uvec rows = {3, 1};
uvec cols = {0, 2, 4};

auto selected_rows = A(rows, full_extent); // Shape (2, 5)
auto selected_cols = A(full_extent, cols); // Shape (4, 3)
auto block         = A(rows, cols);        // Shape (2, 3)
```

Each index vector selects positions along its corresponding axis, in the specified order. Multiple index vectors form a Cartesian product, selecting every combination of the specified positions. Repeated and unsorted indices are allowed.

Index vectors can be combined with scalar indices, `slice`, and `submdspan` native selectors. Omitted trailing axes are selected in full.

Advanced fancy indexing can also use the `indirect(...)` wrapper with `operator[]`:

```cpp
auto selected = A[indirect(rows, full_extent)];
```

This is equivalent to `A(rows, full_extent)`. A single index vector can also be passed directly to `operator[]`:

```cpp
auto selected = A[uvec{3, 1}];
```

Index vectors are zero-based and bounds-checked. An empty index vector produces an empty selection along the corresponding axis.

**See also:** [slice](#slice), [basic slicing](#slicing), [composing views](#composing-views).


<a id="mask-indexing"></a>
### Advanced boolean indexing (`mask_view`)

Advanced boolean indexing selects elements for which a boolean condition or mask is true. The result is a non-owning, one-dimensional `mask_view`.

**Examples:**

```cpp
dmat A(4, 5);

auto positives = A[A > 0.0];

bmat mask(4, 5);
auto selected = A[mask];
```

Boolean masks use `unsigned char`, where zero represents false and nonzero represents true.

The mask must have the same number of elements as the source array; otherwise, `std::invalid_argument` is thrown. Selected elements appear in logical flattened order (`default_layout`), regardless of the source's physical memory layout.

Assignments through a `mask_view` modify the original elements:

```cpp
dvec values = {1, 2, 3, 4};

auto selected = values[values > 2.0];
selected += 10.0; // values becomes {1, 2, 13, 14}

dvec copy(selected); // Independent owning copy
```

**See also:** [view classes](#view-classes), [composing views](#composing-views), [element-wise expressions](#expressions), [lifetime and assignment](#lifetime)

<a id="composing-views"></a>
### Composing views

Views can be further indexed to refine a selection without copying the underlying data. Each new selection is relative to the current view, and the result continues to reference the original array.

The resulting view type depends on the source view and the indexing operation:

| Source view | Basic slicing | Advanced fancy indexing | Boolean indexing |
|---|---|---|---|
| `gslice_view` | `gslice_view` | `indirect_view` | `mask_view` |
| `indirect_view` | `indirect_view` | `indirect_view` | `mask_view` |
| `mask_view` | Not supported | Not supported | `mask_view` |

**Examples:**

```cpp
imat A = {
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {8, 9, 10, 11},
    {12, 13, 14, 15}
};

// Basic slicing followed by fancy indexing.
auto rows = A(slice{1, 4}, full_extent);
auto selected = rows(uvec{2, 0}, full_extent);
// Selects rows 3 and 1 of A.

// Fancy indexing followed by basic slicing.
auto fancy = A(uvec{3, 1}, full_extent);
auto refined = fancy(slice{{}, {}, -1}, slice{0, 3});
// Selects [[4, 5, 6], [12, 13, 14]]

// Boolean indexing of an existing view.
auto positives = refined[refined > 5];
// Selects [6, 12, 13, 14]
```

**See also:** [basic slicing](#slicing), [advanced fancy indexing](#fancy-indexing), [advanced boolean indexing](#mask-indexing), [lifetime and assignment](#lifetime).

## Member functions and operations

<a id="array-attributes"></a><a id="inspection"></a><a id="stride"></a>
### Array attributes

| Member | Description |
|---|---|
| `.rank()` / `.rank_dynamic()` | Number of dimensions / number of runtime dimensions |
| `.extents()` / `.extent(r)` | Array dimensions / size along a specified axis |
| `.size()` / `.empty()` | Total number of elements / whether the array is empty |
| `.stride(r)` | Physical storage stride along axis `r`, measured in elements (`ndarray` only) |

```cpp
auto n = A.size();
auto rows = A.extent(0);
```

<a id="expressions"></a>
### Element-wise expressions

Element-wise functions apply to `ndarray`, views, and nested expressions.
Operators and their operand rules are summarized in [Operators](#operators).
Scalars can be used on either side of binary operations.

Expressions are lazy: an expression node refers to its operands. Keep the
operands alive and do not reassign or move them until the expression is
consumed:

```cpp
dmat A = {{1, 2}, {3, 4}};
dmat B = {{5, 6}, {7, 8}};

dmat C = 2.0 * A + B; // owning result
C += A;               // element-wise compound assignment
C = 0.0;              // fill all existing elements with a scalar
```

An expression can construct an `ndarray`; for compile-time extents the shape is
checked. Assigning an expression to an already sized `ndarray` requires exact
shape match and leaves the destination unchanged on mismatch.

Assignment operators are available for scalar and expression operands:
`=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`. The
buffered overlapping-assignment behavior described below applies only to the
plain assignment operator `=` with an array or view object on the right.
Compound assignments are evaluated element-wise in logical order; an aliased
right-hand side must be evaluated explicitly when it visits other destination
positions (see [aliasing and explicit evaluation](#aliasing)).

<a id="aliasing"></a>
### Aliasing and explicit evaluation

An assignment reads its right-hand side while writing its left-hand side. It is
safe without extra work when each logical position reads the same element it
writes, for example `A = 2.0 * A + 1.0`, or when the right-hand side does not
touch the destination at all.

A lazy expression is dangerous when it reads the destination through a view
that visits the same storage in a different order:

```cpp
dvec a = {1, 2, 3, 4};
auto v = a[uvec{1, 2}];          // logical [a(1), a(2)] = [2, 3]
auto rev = v(slice{{}, {}, -1}); // logical [a(2), a(1)] = [3, 2]

v = (v + 2.0 * rev).eval();      // safe; a becomes {1, 8, 7, 4}
```

Without `.eval()`, the first write changes the value that the second position
reads, producing the wrong result. Evaluation forces the lazy expression into
an owning temporary before any destination element is written. An equivalent
form is to store the expression in an owning `ndarray` first and then assign
that array to the view.

Plain assignment (`=`) from an array or view object is different: the
implementation buffers the source values before writing, so overlapping and
reversed source/destination views are safe in that form. This is a deliberate
exception for `operator=`, not general alias detection. It does not apply to
compound assignments.

Compound assignments (`+=`, `-=`, etc.) update elements in logical order. They
are safe when the right-hand side is a scalar, does not touch the destination,
or only reads the same element it writes. If a compound assignment reads the
destination through a different coordinate order, evaluate the right-hand side
first:

```cpp
dvec b = {1, 2, 3, 4};
auto rev = b(slice{{}, {}, -1});

b += rev.eval(); // safe; b becomes {5, 5, 5, 5}
```

The explicit-evaluation rule follows the same direction as Eigen's documented
aliasing policy and `std::valarray`'s aliasing restriction; it avoids hidden
temporaries in the normal non-aliasing case.

An `indirect_view` may also refer to the same underlying element through several
logical positions (a repeated index). Assignments process logical positions in
order, so compound operations update such an element once per logical position
and a plain assignment keeps the last write. If that is not the intended
result, use unique destination indices or materialize the desired values
explicitly.

<a id="reductions"></a>
### Reductions

All reductions are whole-array operations. They are member functions of
`ndarray`, `gslice_view`, `indirect_view`, `mask_view`, and value expressions;
no temporary owning copy is required. Axis-based reductions are not part of
v0.1.

<a id="sum_prod"></a>
#### `.sum()` and `.prod()`

Return the sum or product of all elements as `value_type`.

- Empty `sum()` returns a value-initialized result (`T{}`).
- Empty `prod()` returns 1.

```cpp
dmat A = {{1, 2}, {3, 4}};
double total = A.sum();     // 10
double product = A.prod();  // 24
```

**See also:** [`.min()` / `.max()`](#min_max), [`.mean()`](#mean).

<a id="min_max"></a>
#### `.min()` and `.max()`

Return the minimum or maximum element as `value_type`. On empty input they
return a value-initialized result.

```cpp
double lo = A.min();
double hi = A.max();
```

**See also:** [`.argmin()` / `.argmax()`](#argmin_argmax),
[`.sum()` / `.prod()`](#sum_prod).

<a id="mean"></a>
#### `.mean()`

Return the arithmetic mean. For integral input the result is a floating-point
type. Throws `std::runtime_error` for an empty array.

```cpp
double average = A.mean();
```

**See also:** [`.var()` / `.std()`](#var_std), [`.sum()`](#sum_prod).

<a id="var_std"></a>
#### `.var()` and `.std()`

Return the population variance (`ddof = 0`) and standard deviation. For complex
input the results are real-valued. Throws `std::runtime_error` for an empty
array.

```cpp
double variance = A.var();
double deviation = A.std();
```

**See also:** [`.mean()`](#mean).

<a id="argmin_argmax"></a>
#### `.argmin()` and `.argmax()`

Return the first flat index attaining the minimum or maximum. The index is in
logical `default_layout` order: C-order for row-major default, F-order for
column-major default. Throws `std::runtime_error` on empty input.

```cpp
size_type i = A.argmin();
size_type j = A.argmax();
```

**See also:** [`.min()` / `.max()`](#min_max),
[`flat_unchecked()`](#element-access).

<a id="any_all"></a>
#### `.any()` and `.all()`

Return `bool` indicating whether any/all elements are nonzero. On empty input,
`any()` is false and `all()` is true.

```cpp
bool has_positive = (A > 0.0).any();
bool all_positive = (A > 0.0).all();
```

**See also:** [advanced boolean indexing](#mask-indexing),
[expressions](#expressions).

<a id="element-wise-functions"></a><a id="functions"></a>
## Element-wise functions

These free functions accept arrays, views, or value expressions and apply an
operation to each element, returning a lazy value expression. They do not
automatically create intermediate owning arrays. Binary functions accept two
array-like operands with matching shapes, or a scalar operand, and follow the
type compatibility rules described under [Operators](#operators); the operation
must be valid for the operand types.

For more on lazy results, see [Value expressions](#value-expressions) and
[Element-wise expressions](#expressions).

<a id="mathematical-functions"></a>
### Mathematical functions

| Function | Description |
|---|---|
| `abs(x)` | Magnitude of each element; for complex input, the result is real |
| `exp(x)` | Exponential |
| `log(x)` | Natural logarithm |
| `log10(x)` | Base-10 logarithm |
| `sqrt(x)` | Square root |

<a id="complex-number-functions"></a>
### Complex-number functions

| Function | Description |
|---|---|
| `conj(x)` | Complex conjugate |
| `real(x)` | Real component |
| `imag(x)` | Imaginary component |
| `arg(x)` / `angle(x)` | Phase angle |

For complex input, `real`, `imag`, `arg`, and `angle` produce real-valued
expressions; `conj` preserves complex values.

<a id="trigonometric-functions"></a>
### Trigonometric functions

| Function | Description |
|---|---|
| `sin(x)` / `cos(x)` / `tan(x)` | Trigonometric functions |
| `asin(x)` / `acos(x)` / `atan(x)` | Inverse trigonometric functions |

<a id="hyperbolic-functions"></a>
### Hyperbolic functions

| Function | Description |
|---|---|
| `sinh(x)` / `cosh(x)` / `tanh(x)` | Hyperbolic functions |

<a id="binary-functions"></a>
### Binary functions

| Function | Description |
|---|---|
| `pow(x, y)` | Element-wise exponentiation |
| `atan2(x, y)` | Two-argument arctangent |

**Examples:**

```cpp
dmat A = {{1.0, 2.0}, {3.0, 4.0}};
dmat B = sqrt(A) + pow(A, 2);
dvec positive = A[A > 0.0];
```

**See also:** [Operators](#operators), [Element-wise expressions](#expressions),
[reductions](#reductions), [advanced boolean indexing](#mask-indexing).

## Miscellaneous

<a id="assignment"></a><a id="lifetime"></a>
### Assignment, copies and lifetime

`ndarray` owns its elements. `gslice_view`, `indirect_view`, and `mask_view` are
non-owning views over that storage. Keep the owner alive and do not reallocate,
move, or otherwise replace the owning storage while using a view that refers to
it. Modifying an element through a view modifies the original array.

Copying a view handle creates another handle to the same elements. Assigning to
an existing view is element assignment, not rebinding:

```cpp
dvec a = {1, 2, 3, 4};
auto dst = a(slice{1, 4});
auto src = a(slice{0, 3});
dst = src; // writes into a; dst still refers to its original slice
```

View assignment writes through to the referenced elements. When the right-hand
side is an array or view object, the source is buffered before writing, so
overlapping source/destination views and reversed source mappings are safe.
Assignment from a scalar fills the selected elements. Assignment from an
expression or another view requires matching shapes and throws
`std::invalid_argument` on mismatch without writing. For aliasing inside a lazy
expression, see [aliasing and explicit evaluation](#aliasing).

<a id="layout"></a>
### Memory layout and configuration

Each `ndarray` has a `LayoutPolicy`:

- `layout_right`: row-major, with the last axis contiguous; the default;
- `layout_left`: column-major, with the first axis contiguous.

The default is row-major. To build with column-major as `default_layout`, use
the CMake option `-DNUMCXX_DEFAULT_LAYOUT_LEFT=ON`, or define
`NUMCXX_DEFAULT_LAYOUT_LEFT` at compile time. Explicit layouts can always be
requested in a template argument:

```cpp
ndarray<double, dextents<2>, layout_left> L(3, 4);
```

`default_layout` is the alias used by `vec`, `mat`, `cube`, their typed aliases,
and the logical `flat()` order. Layout affects physical storage, `data()`,
iterators, and `data()`-based traversal. It does not change logical element
indexing, nested initializer-list construction, or `flat()` order. For example,
in a row-major build, `L.flat(0)` still means logical `(0, 0)` for an explicit
`layout_left` array.

Both default layouts are first-class build configurations and are covered by
the test suite.

**See also:** [`ndarray`](#ndarray), [dynamic aliases](#dynamic-aliases),
[Array attributes](#array-attributes).

<a id="low-level"></a>
### Owning-array interop

The mdspan-oriented interface belongs only to an owning `ndarray`:

- [`ndarray`](#ndarray) provides iterators and the `.stride(r)`,
  [`.data()`](#data), and [`.to_mdspan()`](#to-mdspan) interfaces described
  above.
- `begin()/end()` iterate contiguous physical storage. For a default-layout
  array this is the same order as `flat()`; for a non-default layout it is the
  physical order.

Views are non-owning logical selections. A reversed slice or indirect selection
cannot always be represented by one pointer and a simple set of strides. Views
provide element access, shape queries, reductions, write-through assignment,
and `.eval()` rather than owning-array storage interop.

`full_extent`, `extent_slice`, and `range_slice` are available in namespace
`numcxx` for interoperability with the `submdspan` selector model.

<a id="errors"></a>
### Errors and namespace

All public names are in `namespace numcxx`.

- Checked element access, out-of-range scalar indices, and out-of-range fancy
  index vectors throw `std::out_of_range`.
- Zero slice step, negative runtime dimensions, invalid native selectors/ranges,
  mask-size mismatches, invalid initializer lists, expression construction with
  mismatched extents, and assignment shape mismatches throw
  `std::invalid_argument`.
- Checked assignment validates shape before writing; a mismatch leaves the
  destination unchanged.
- `NUMCXX_NO_DEBUG` disables internal assertions only. Public input validation
  and its exceptions remain active.
- With `NUMCXX_NO_EXCEPTIONS`, reported errors terminate through NumCxx's failure
  handler instead of throwing.
- `flat_unchecked()`, rank-1 `A[i]`, and other explicitly unchecked operations
  require valid in-range arguments.

The exception type is the stable contract; message wording is diagnostic text.
Where NumPy has the same concept, NumCxx uses the same wording: for example
`index 5 is out of bounds for axis 0 with size 3`,
`index 5 is out of bounds for size 3` for flat indexing,
`slice step cannot be zero`, `negative dimensions are not allowed`, and
`operands could not be broadcast together with shapes (2,2) (3,3)` for
non-matching expression shapes.

**See also:** [`flat()`](#element-access), [`slice`](#slice),
[advanced boolean indexing](#mask-indexing).

<a id="numpy-to-numcxx-syntax-conversion"></a>
### NumPy-to-NumCxx syntax conversion

This table relates common NumPy expressions to the NumCxx v0.1 API. It is a
guide for translating code, not a source-compatible interface: NumCxx uses C++
types and syntax, and some operations have different semantics.

```cpp
#include <numcxx.h>
using namespace numcxx;
```

| NumPy | NumCxx | Notes |
|---|---|---|
| `np.array([[1, 2], [3, 4]])` | `imat A = {{1, 2}, {3, 4}};` | Nested initializer lists create owning arrays. |
| `np.zeros((m, n))` | `dmat A(m, n); A = 0.0;` | Construct with extents, then fill with a scalar. |
| `A[i, j]` | `A(i, j)` | `operator()` is checked and supports negative indices. |
| `A[i]` | `A(i)` | Selects axis 0 and returns a view of the remaining axes. |
| `A[:, j]` | `A(full_extent, j)` | `full_extent` selects an entire axis. |
| `A[1:4, ::2]` | `A(slice{1, 4}, slice{{}, {}, 2})` | Stop is exclusive; omitted slice bounds are written `{}`. |
| `A[::-1, :]` | `A(slice{{}, {}, -1}, full_extent)` | A negative step reverses the selected axis. |
| `A[[3, 1], :]` | `A(uvec{3, 1}, full_extent)` | `uvec` is a rank-1 array of unsigned indices. |
| `A[A > 0]` | `A[A > 0]` | Returns a one-dimensional, write-through `mask_view`. |
| `A + 1` | `A + 1` | Element-wise expression; materialize it with `dmat B = A + 1;`. |
| `A * B` | `A * B` | Element-wise multiplication; array operands must have the same shape. |
| `np.sum(A)` | `A.sum()` | Whole-array reduction; axis-based reductions are not in v0.1. |

#### Important differences

- NumCxx uses `()` for multidimensional element access and slicing. `[]` is
  element access for rank-1 arrays; in C++23, comma-separated indices also
  provide unchecked multidimensional element access on `ndarray`,
  `gslice_view`, and `indirect_view`. Single-argument `[]` forms introduce
  packaged basic slicing, advanced fancy indexing, or advanced boolean
  indexing.
- All three selection types produce non-owning views in NumCxx. They write
  through to the original array. Construct an `ndarray`
  to make an independent copy, for example
  `dmat copy = A(slice{0, 2}, full_extent);`.
- NumPy's multiple integer index arrays use paired/broadcast advanced indexing.
  NumCxx index vectors select axes independently and form a Cartesian product:
  `A(uvec{0, 2}, uvec{1, 3})` selects a 2-by-2 block.
- NumCxx expressions do not broadcast array operands; their shapes must match.
- `np.sum(A, axis=...)` has no direct v0.1 equivalent. Reductions operate on
  the whole array.

**See also:** [element access](#element-access), [basic slicing](#slicing),
[advanced fancy indexing](#fancy-indexing),
[advanced boolean indexing](#mask-indexing),
[expressions](#expressions), [reductions](#reductions).

<a id="quick-tour"></a>
### Quick tour

```cpp
#include <numcxx.h>
#include <iostream>

namespace nc = numcxx;

int main() {
  nc::dmat A = {{1, 2, 3}, {4, 5, 6}};

  auto row = A(1, nc::full_extent); // non-owning row view; shape (3)
  row += 10.0;                  // modifies the second row of A as well

  nc::dmat B = A + 1.0;         // element-wise; result owns its storage
  nc::dmat reversed = A(nc::slice{{}, {}, -1}, nc::full_extent); // owning reversed copy
  nc::dvec selected = A[A > 10.0]; // owning copy of selected values

  std::cout << B(1, 2) << '\n'; // 17
}
```

The complete source is available in
[examples/example.cpp](../examples/example.cpp).

The three ideas used throughout this reference are:

1. **`ndarray` owns its storage.**
2. **Indexing an array produces a non-owning view.** A view reads and writes the
   original array.
3. **Constructing an `ndarray` from a view or expression, or calling `.eval()`,
   materializes an independent owning copy.**

<a id="scope"></a>
### Scope and compatibility notes

NumCxx v0.1 is a dense numeric array library providing creation, element
access, basic slicing, advanced fancy indexing, advanced boolean indexing,
element-wise expressions, and whole-array reductions. It does **not** provide
linear algebra (inverse, determinant, norms, matrix multiplication), sparse
arrays, random generation, printing/formatting, file I/O, or axis-based
reductions.

- `*` is always element-wise. `A * B` is not a matrix product.
- `vec` is a general rank-1 array, not a separate column or row class.
- Row-major is the default, unlike Armadillo's column-major default. The default
  is selectable at build time; see [memory layout](#layout).
- The supported `mdspan`/`submdspan` selector vocabulary is described in
  [basic slicing](#slicing) and [native selectors](#native-selectors).
