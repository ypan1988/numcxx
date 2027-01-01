# API Documentation for NumCxx 0.1

## Using this reference

- NumPy users: see the
  [NumPy-to-NumCxx syntax conversion](#numpy-to-numcxx-syntax-conversion).
- First-time users: start with the [quick tour](#quick-tour), then look up
  individual entries below.

<a id="overview"></a>
## Overview

- [`ndarray` class and type aliases](#array-types-and-views)
- [Slice specifiers and views](#selectors-and-views)
- [Indexing and slicing](#indexing-and-slicing)
- [Member functions and operations](#member-functions-and-operations)
- [Miscellaneous](#miscellaneous)

<a id="array-types-and-views"></a>
### `ndarray` class and type aliases

| Entry | Description |
|---|---|
| [`ndarray`](#ndarray) | dense, owning N-dimensional array |
| [`vec` / `mat` / `cube`](#dynamic-aliases) | rank-1, rank-2 and rank-3 aliases of `ndarray` with runtime extents (using `dextents`) |
| [`vec_fixed` / `mat_fixed` / `cube_fixed`](#fixed-size-aliases) | rank-1, rank-2 and rank-3 aliases of `ndarray` with compile-time extents (using `extents` with all extents static) |

<a id="selectors-and-views"></a>
### Slice specifiers and views

| Entry | Description |
|---|---|
| [`slice`](#slice) | NumPy-style slice specifier used by basic slicing and advanced fancy indexing |
| [`submdspan` native selectors](#native-selectors) | Native axis selectors from `submdspan`, supported in basic slicing and advanced fancy indexing |
| [`gslice_view`](#view-classes) | Non-owning multidimensional view produced by basic slicing |
| [`indirect_view`](#view-classes) | Non-owning multidimensional view produced by advanced fancy indexing  |
| [`mask_view`](#view-classes) | Non-owning one-dimensional view produced by boolean-mask indexing |

<a id="indexing-and-slicing"></a>
### Indexing and slicing

| Entry | Description |
|---|---|
| [element access](#element-access) | `()` (multi-index); `[]` (rank-1 in C++20; multi-index since C++23); `flat()` and `flat_unchecked()` |
| [basic slicing](#slicing) | NumPy-style `slice` and [`submdspan` native selectors](#native-selectors); produces a `gslice_view` |
| [advanced fancy indexing](#fancy-indexing) | one or more `uvec` index vectors, optionally combined with basic-slicing specifiers; produces an `indirect_view` |
| [advanced boolean indexing](#mask-indexing) | boolean expressions or byte masks; produces a `mask_view` |

<a id="member-functions-and-operations"></a>
### Member functions and operations

| Entry | Description |
|---|---|
| [creating arrays](#creating-arrays) | sized construction, initializer lists, copying expressions |
| [array inspection](#inspection) | `.size()`, `.empty()`, `.extent()`, `.data()`, iterators |
| [expressions](#expressions) | element-wise operators, functions, and assignment |
| [`.eval()`](#eval) | materialize a view or lazy expression as an owning array |
| [reductions](#reductions) | `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all` |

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

## `ndarray` class, type aliases, and views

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
dmat D = A;                        // Deep copy
dmat E = std::move(A);             // Move construction
```

**See also:** [dynamic aliases](#dynamic-aliases), [fixed-size aliases](#fixed-size-aliases), [creating arrays](#creating-arrays), [memory layout](#layout), [lifetime and assignment](#lifetime).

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

| Type | Created by | Meaning |
|---|---|---|
| `gslice_view` | basic slicing with `()`, `slice`, `gslice`, or a single-slice `[]` | non-owning view of a regular subarray |
| `indirect_view` | advanced fancy indexing with `indirect`, index vectors, or `A[uvec]` | non-owning view of discrete/mixed selections |
| `mask_view` | advanced boolean indexing with `A[mask]` | non-owning one-dimensional selection of masked elements |

All three are views over storage owned elsewhere. They support element access,
`flat()/flat_unchecked()`, whole-array reductions, write-through assignment,
expression operations, and [`.eval()`](#eval). Any view can also be
materialized by constructing an `ndarray` from it.

Views are created only by array indexing and slicing. Their internal descriptors
are not public constructor inputs. A view is a logical handle, not an `mdspan`:
it deliberately exposes no backing mdspan, accessor, data handle, stride, or
reversal metadata. Those concepts cannot describe a view that reverses axes or
maps coordinates individually. Use element access, `flat()`, and `.eval()`.

View handles use shallow const semantics, like `std::mdspan` and `std::span`: a
`const` view object can still modify its referenced elements. Use a view whose
element type is const, such as a view obtained from a `const ndarray`, for
read-only access. An owning `const ndarray` is read-only.

**See also:** [basic slicing](#slicing),
[advanced fancy indexing](#fancy-indexing),
[advanced boolean indexing](#mask-indexing), [lifetime](#lifetime).

## Indexing and slicing

<a id="element-access"></a>
### Element access

Member access is available on `ndarray`, `gslice_view`, `indirect_view`, and
`mask_view` as applicable.

| Form | Meaning | Checked | Negative index |
|---|---|---|---|
| `A(i, j, ...)` | multidimensional access, one index per selected axis | yes | yes |
| `A[i, j, ...]`, C++23 | multidimensional access, one index per axis | no | no |
| `A[i]`, rank-1 | physical linear access | no | no |
| `A.flat(i)` | logical flattened access in `default_layout` order | yes | yes |
| `A.flat_unchecked(i)` | logical flattened access in `default_layout` order | no | no |

Indexing is zero-based. `operator()` accepts negative indices, which count from
the end of the corresponding axis:

```cpp
A(1, 2) = 7.0;
double x = A(-1, -1); // same as A(A.extent(0) - 1, A.extent(1) - 1)
```

If every supplied argument is an integer but fewer than `rank()` arguments are
supplied, trailing axes are selected in full and the result is a view:

```cpp
auto row = A(1);       // rank-1 view of row 1
auto plane = cube(2);  // rank-2 view of plane 2
```

Scalar integer indices are integral types other than `bool`. Bounds are checked
for partial scalar indexing as well as ordinary element access. A full set of
scalar integers returns an element; fewer than `rank()` returns a view.

`flat()` and `flat_unchecked()` use the **logical flattened order** of
`default_layout`: for `layout_right`, the last axis varies fastest; for
`layout_left`, the first axis varies fastest. This order is independent of the
array's physical `LayoutPolicy` and independent of whether a view is reversed or
indirect:

```cpp
ndarray<double, dextents<2>, layout_left> L(2, 3);
auto first = L.flat(0); // logical (0, 0), not necessarily L.data()[0]
```

For a reversed, strided, or indirectly indexed view, `flat()` follows that view's own
logical shape and coordinates.

Before C++23, `A[i]` is element access only for rank-1 objects. With C++23
multidimensional subscripting, `A[i, j, ...]` accesses an element on
`ndarray`, `gslice_view`, and `indirect_view`; it takes exactly one index per
axis and is unchecked, with no negative indices. `operator()` remains checked
and supports negative indices. On higher-rank objects, single-argument `[]`
forms are still used for basic slicing, advanced fancy indexing, and advanced
boolean indexing.

**See also:** [basic slicing](#slicing),
[advanced fancy indexing](#fancy-indexing),
[advanced boolean indexing](#mask-indexing), [errors](#errors).

<a id="slicing"></a>
### Basic slicing (`gslice_view`)

Basic slicing is written like element access, but with at least one non-scalar
basic slice specifier (such as `slice` or `full_extent`). The result is a
`gslice_view`:

```cpp
dmat A(4, 5);

auto rows = A(slice{1, 3}, full_extent);    // rows 1 and 2; shape (2, 5)
auto cols = A(full_extent, slice{0, 5, 2}); // columns 0, 2, 4
auto row  = A(1, full_extent);              // rank reduction; shape (5)
```

`full_extent` selects the entire axis and is equivalent in meaning to `slice{}`.
Trailing specifiers may be omitted and default to `full_extent`. See
[`slice`](#slice) and [native selectors](#native-selectors) for details.

The selection can be packaged with `gslice(...)`:

```cpp
auto rows = A[gslice(slice{1, 3}, full_extent)];
```

This is equivalent to `A(slice{1, 3}, full_extent)`. A one-axis basic selection
also accepts the direct form `A[slice{...}]`. On a rank-1 array, `A[i]` remains
unchecked physical element access.

<a id="fancy-indexing"></a>
### Advanced fancy indexing (`indirect_view`)

Advanced fancy indexing selects discrete coordinates along one or more axes
and returns an `indirect_view`. An index vector is a `uvec` (a rank-1
`size_type` array).

```cpp
imat A(4, 5);

uvec rows = {3, 1};
uvec cols = {0, 2, 4};

auto selected_rows = A(rows, full_extent);  // shape (2, 5)
auto selected_cols = A(full_extent, cols);  // shape (4, 3)
auto block = A(rows, cols);                 // shape (2, 3)
```

- Index vectors are zero-based, unsigned, bounds-checked, and used in the order
  given. Repeated indices and unsorted indices are allowed. An empty index
  vector produces a zero-length axis.
- Multiple index vectors select coordinates independently on their axes. They
  form the Cartesian product (outer indexing); there is no NumPy-style paired or
  broadcast advanced indexing.
- Index vectors may be mixed with integers, `slice`, `full_extent`, and native
  selectors. Omitted trailing axes default to `full_extent`.
- The selection can be packaged with `indirect(...)`:

```cpp
auto rows = A[indirect(rows, full_extent)]; // same as A(rows, full_extent)
```

- A single `uvec` can also be passed directly to `[]`:

```cpp
auto direct_rows = A[uvec{3, 1}]; // trailing axes are full
auto first_row = direct_rows[uvec{1}];
```

  The result is an `indirect_view` for `ndarray`, `gslice_view`, and
  `indirect_view`.
- Advanced fancy indexing composes with further slicing relative to the
  current view's logical coordinates:

```cpp
auto rows = A(uvec{3, 1}, full_extent);
auto refined = rows(uvec{1, 0}, slice{0, 3}); // shape (2, 3)
```

Scaling or selecting through an indirect view never modifies its parent view's
mapping. A scalar index on an indirect view removes that logical axis.

**See also:** [`slice`](#slice),
[advanced boolean indexing](#mask-indexing),
[view classes](#view-classes), [lifetime](#lifetime).

<a id="mask-indexing"></a>
### Advanced boolean indexing (`mask_view`)

Advanced boolean indexing selects elements for which a mask is true and returns
a one-dimensional `mask_view`.

```cpp
dmat A(4, 5);
auto positives = A[A > 0.0];

bmat mask(4, 5);            // byte array: zero is false, nonzero is true
auto selected = A[mask];
```

The mask must contain the same number of elements as the array; a mismatch
throws `std::invalid_argument`. The result is always one-dimensional, with
elements in logical flattened order (`default_layout`). The operation supports
rank-2 and higher arrays, explicit layouts, and reversed or strided source views.
It is available on `ndarray`, `gslice_view`, `indirect_view`, and
`mask_view`. Masking a `mask_view` further filters its current logical
selection and still writes through to the original elements.

A `mask_view` is non-owning. It supports element access, write-through
assignment, expression operations, reductions, `.eval()`, and materialization
into an owning array:

```cpp
dvec values = {1, 2, 3, 4};
auto selected = values[values > 2.0];
selected += 10.0;             // modifies the selected values in values

dvec copy(selected);          // independent owning copy
```

**See also:** [view classes](#view-classes), [expressions](#expressions),
[reductions](#reductions), [lifetime](#lifetime).

## Member functions and operations

<a id="creating-arrays"></a>
### Creating arrays

Use a sized constructor, a nested initializer list, or an expression/view:

```cpp
dvec v(5);
dmat A(2, 3);
A = 0.0;

imat22 M = {{1, 2}, {3, 4}};
dmat B = {{1, 2, 3}, {4, 5, 6}};

dmat C = 2.0 * A + B;       // value expression
dvec row_copy = A(1, full_extent);
dvec only_positive = A[A > 0.0];
```

Construction from an expression always creates an owning array. Construction
from a nested list requires a rectangular list compatible with the extents.

There are no `zeros`, `ones`, `eye`, or random-fill helpers in v0.1. To fill an
already sized array, assign a scalar (`A = value`).

**See also:** [`ndarray`](#ndarray), [`eval()`](#eval),
[lifetime and assignment](#lifetime).

<a id="inspection"></a>
### Array inspection

| Member | Result |
|---|---|
| `.rank()` / `.rank_dynamic()` | total rank / number of run-time extents |
| `.extent(r)` / `.extents()` | size of axis `r` / the extents object |
| `.size()` / `.empty()` | total number of elements / `size() == 0` |
| `.stride(r)` | physical mdspan stride for axis `r`; `ndarray` only |
| `.data()` | pointer to physical storage; `ndarray` only |
| `.to_mdspan()` | mdspan view of the owning array; `ndarray` only |

```cpp
size_type n = A.size();
index_type rows = A.extent(0);
double* p = A.data();
auto span = A.to_mdspan();
```

`data()` points to contiguous physical storage. For `ndarray`, `begin()`,
`end()`, `cbegin()`, and `cend()` provide contiguous random-access iterators,
with mutable and const forms. Iteration follows physical storage order; for the
default layout this is the same as `flat()` order. Non-default-layout arrays
iterate in their physical order.

Shape queries work on all owning arrays and views. `data()`, `stride()`,
`to_mdspan()`, and the iterators are owning-`ndarray` interfaces only.

**See also:** [owning-array interop](#low-level), [layout](#layout).

<a id="expressions"></a>
### Element-wise expressions

Operators and element-wise functions apply to `ndarray`, views, and nested
expressions. Scalars are accepted on either side of binary operations.

| Operators | Meaning |
|---|---|
| `+`, `-`, `*`, `/`, `%` | element-wise arithmetic |
| `&`, `\|`, `^`, `<<`, `>>` | bitwise operations on integral arrays |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | element-wise comparison |
| `&&`, `\|\|` | element-wise logical AND / OR |
| unary `+`, `-`, `~`, `!` | element-wise unary operations |

`*` is multiplication of corresponding elements, **not** matrix multiplication.
Array operands must have identical shapes; v0.1 has no broadcasting and no
matrix product. Comparisons and logical operators produce boolean expressions
that can be used as masks.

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

<a id="functions"></a>
### Element-wise functions

These functions take arrays, views, or expressions and return lazy expressions:

| Function | Operation |
|---|---|
| `abs(x)` | magnitude; for complex input the result is real |
| `conj(x)`, `real(x)`, `imag(x)` | complex conjugate and real/imaginary components |
| `arg(x)`, `angle(x)` | phase angle |
| `exp(x)`, `log(x)`, `log10(x)`, `sqrt(x)` | exponential and logarithmic functions |
| `sin(x)`, `cos(x)`, `tan(x)` | trigonometric functions |
| `asin(x)`, `acos(x)`, `atan(x)` | inverse trigonometric functions |
| `sinh(x)`, `cosh(x)`, `tanh(x)` | hyperbolic functions |
| `pow(x, y)`, `atan2(x, y)` | binary element-wise functions |
| unary `+`, `-`, `~`, `!` | element-wise unary operators |

**Examples:**

```cpp
dmat A = {{1.0, 2.0}, {3.0, 4.0}};
dmat B = sqrt(A) + pow(A, 2);
dvec positive = A[A > 0.0];
```

**See also:** [operators](#expressions), [reductions](#reductions),
[advanced boolean indexing](#mask-indexing).

<a id="eval"></a>
### `.eval()`

Member function of `gslice_view`, `indirect_view`, `mask_view`, and lazy value expressions.

Materialize the view or expression as an owning array:

```cpp
dmat A = {{1, 2, 3}, {4, 5, 6}};
auto view = A(slice{0, 2}, full_extent);
dmat copy(view);              // owning copy by ndarray construction
auto also_copy = view.eval(); // owning copy
```

The result of `.eval()` on any view is
`ndarray<value_type, extents_type, default_layout>`. It preserves the view's
extents type, including static extents and mixed static/dynamic extents. The
result owns independent storage. A `mask_view` has `extents_type = dextents<1>`,
so its owning result is a dynamic one-dimensional array; it can also be
materialized by constructing an `ndarray` from it, as shown in
[advanced boolean indexing](#mask-indexing).

**See also:** [`ndarray`](#ndarray), [lifetime and assignment](#assignment).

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
[array inspection](#inspection).

<a id="low-level"></a>
### Owning-array interop

The mdspan-oriented interface belongs only to an owning `ndarray`:

- `ndarray` provides `data()`, `to_mdspan()`, `begin()`, `end()`, `cbegin()`,
  `cend()`, and `stride(r)`.
- `begin()/end()` iterate contiguous physical storage. For a default-layout
  array this is the same order as `flat()`; for a non-default layout it is the
  physical order.
- `to_mdspan()` returns a view of the owning contiguous storage with its actual
  `Extents` and `LayoutPolicy`.

Views are logical handles and intentionally do not expose `mdspan_type`,
`layout_type`, `data_handle()`, `stride()`, `accessor()`, `reverse_dims()`, or
`has_reversed_dim()`. A reversed slice or an indirect view is not described by
one base pointer and affine mdspan strides; pretending otherwise would be an
incorrect low-level interface. The public view API is logical element access,
`flat()`, shape queries, reductions, write-through assignment, and `.eval()`.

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
