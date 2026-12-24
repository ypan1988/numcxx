# API Documentation for NumCxx 0.1

## Overview
+ [ndarray, vector, matrix and cube classes](#ndarray-classes)
+ [indexing and slicing](#indexing-and-slicing)
+ [member functions and variables](#member-functions-and-variables)
+ [reductions](#reductions)

<a id="ndarray-classes"></a>
## NdArray, Vector, Matrix and Cube Classes
| | |
|---|---|
| **[`ndarray`](#ndarray-def)** | dense N-d array class |
| **[`vec` / `vec_fixed`](#vec-def)** | 1-d vector class (ndarray alias) |
| **[`mat` / `mat_fixed`](#mat-def)** | 2-d matrix class (ndarray alias) |
| **[`cube` / `cube_fixed`](#cube-def)** | 3-d cube class (ndarray alias) |
| **[operators](#operators)** | +, −, *, %, /, ==, !=, <=, >=, <, >, &&, \|\| |

<a id="indexing-and-slicing"></a>
## Indexing and Slicing
| | |
|---|---|
| **[element access](#element-access)** | multi-dim access via `()`, physical access via `[]` / `at()` and logical access via `flat()` / `flat_unchecked()` |
| **[`slice(start, stop, step=1)`](#slice-def)** | NumPy-style slice descriptor; one dimension per call |
| **[basic slicing](#gslice-view-def)** | ranges and rank reduction via `()` or `[gslice(...)]` |
| **[fancy indexing](#indirect-view-def)** | discrete and mixed selection via `()` or `[indirect(...)]` |
| **[mask indexing](#mask-view-def)** | boolean filtering via `[mask]` |


<a id="member-functions-and-variables"></a>
## Member Functions and Variables

<a id="ndarray-def"></a>
### `ndarray<T, Extents, LayoutPolicy>`
+ `ndarray` is a template class that represents a **generic, multidimensional array**.
	+ **`T`**: the type (`double`, `float`, `int`, ...) of the stored elements.
	+ **`Extents`**: describes the rank (i.e., number of dimensions) and size of each dimension. You can choose:
	    + Dynamic extents with `dextents<Rank>` (e.g., dextents<2> for a 2-D ndarray whose shape is decided at run-time).
		+ Compile-time extents with `extents<Dims...>`(e.g., extents<2, 3> for a fixed 2x3 ndarray).
	+ **`LayoutPolicy`**: specifies how multidimensional indices are mapped to linear storage. Two options are available, namely `layout_right` (row-major ordering) and `layout_left` (column-major ordering). Row-major is the default; configure with `-DNUMCXX_DEFAULT_LAYOUT_LEFT=ON` to use column-major as the default layout.
+ Constructors:
    + `ndarray(SizeTypes... dyn_exts)` - with dynamic extents (rank must match `Extents::rank()`).
    + `ndarray(const ndarray &other)` - copy constructor.
    + `ndarray(ndarray &&other)` - move constructor.
    + `ndarray(const gslice_view<T, Ex, Lp> &sv)` - from a slice view.
    + `ndarray(const mask_view<T> &mv)` - from a mask view.
    + `ndarray(const indirect_view<T> &iv)` - from an indirect view.

+ Examples:

```cpp
ndarray<double, dextents<2>, layout_right> m1(3, 4);
ndarray<double, extents<3, 4>> m2;
m1(0, 1) = 5.0;
```

+ vector, matrix, cube classes are type aliases that fix the `Extents` / `LayoutPolicy` parameter of `ndarray`:

  |dimensions|dynamic extents|fixed extents|
  |----------|---------------|-------------|
  |1D|`vec<T> = ndarray<T, dextents<1>>`|`vec_fixed<T, N> = ndarray<T, extents<N>>`|
  |2D|`mat<T> = ndarray<T, dextents<2>>`|`mat_fixed<T, M, N> = ndarray<T, extents<M, N>>`| 
  |3D|`cube<T> = ndarray<T, dextents<3>>`|`cube_fixed<T, M, N, K> = ndarray<T, extents<M, N, K>>`|

<a id="vec-def"></a>
### `vec<T>` / `vec_fixed<T, N>`
+ Type alias for 1D `ndarray`.
+ For convenience, the following vector typedefs are defined:
    
```cpp
// dynamic vectors
dvec = vec<double>
fvec = vec<float>
ivec = vec<int>
uvec = vec<unsigned>

// static vectors: vec_fixed<T, N>, with N = 2, 3, 4
dvec2 / dvec3 / dvec4 = vec_fixed<double,N>
fvec2 / fvec3 / fvec4 = vec_fixed<float, N>
ivec2 / ivec3 / ivec4 = vec_fixed<int, N>
uvec2 / uvec3 / uvec4 = vec_fixed<unsigned, N>
```

<a id="mat-def"></a>
### `mat<T>` / `mat_fixed<T, M, N>`
+ Type alias for 2D `ndarray`.
+ For convenience, the following matrix typedefs are defined:

```cpp
// dynamic matrices
dmat = mat<double>
fmat = mat<float>
imat = mat<int>
umat = mat<unsigned>

// static square matrices: mat_fixed<T, N, N>, with N = 2, 3, 4
dmat22 / dmat33 / dmat44 = mat_fixed<double, N, N>
fmat22 / fmat33 / fmat44 = mat_fixed<float, N, N>
imat22 / imat33 / imat44 = mat_fixed<int, N, N>
umat22 / umat33 / umat44 = mat_fixed<unsigned, N, N>
```

<a id="cube-def"></a>
### `cube<T>` / `cube_fixed<T, M, N, K>`
+ Type alias for 3D `ndarray`.
+ For convenience, the following cube typedefs are defined:

```cpp
// dynamic cubes
dcube = cube<double>
fcube = cube<float>
icube = cube<int>
ucube = cube<unsigned>

// static cubes: cube_fixed<T, N, N, N>, with N = 2, 3, 4
dcube222 / dcube333 / dcube444 = cube_fixed<double, N, N, N>
fcube222 / fcube333 / fcube444 = cube_fixed<float, N, N, N>
icube222 / icube333 / icube444 = cube_fixed<int, N, N, N>
ucube222 / ucube333 / ucube444 = cube_fixed<unsigned, N, N, N>
```

<a id="operators"></a>
### Operators: `+, -, *, %, /, ==, !=, <=, >=, <, >, &&, ||`

- Overloaded operators for `ndarray`, `vec / vec_fixed`, `mat / mat_fixed`, `cube / cube_fixed`, and compatible NumCxx expressions.
- Operations are performed element-wise.
- Array operations require compatible shapes.
- Scalar operations apply the scalar to each element.

**Operations:**

| operator | operation |
|---|---|
| `+` | element-wise addition of two objects, or addition of an object and a scalar |
| `-` | element-wise subtraction of two objects, subtraction involving a scalar, or negation of an object |
| `*` | element-wise multiplication of two objects, or multiplication of an object by a scalar |
| `/` | element-wise division of two objects, or division involving a scalar |
| `%` | element-wise modulo of two objects, or modulo involving a scalar |
| `==` | element-wise equality comparison |
| `!=` | element-wise inequality comparison |
| `>=` | element-wise greater-than-or-equal comparison |
| `<=` | element-wise less-than-or-equal comparison |
| `>` | element-wise greater-than comparison |
| `<` | element-wise less-than comparison |
| `&&` | element-wise logical AND |
| `\|\|` | element-wise logical OR |

Value expressions can directly construct an `ndarray` or be assigned to an
already-sized array. Construction deduces dynamic extents from the expression;
assignment requires the destination shape to match.

Expressions are lazy views over their operands. Keep operands alive and
structurally unchanged until the expression is consumed; moving, reassigning,
or otherwise reallocating an operand invalidates a stored expression. Element
writes that do not reallocate storage are observed when the expression is
evaluated.

View handles provide `.eval()` to materialize an owning copy as
`ndarray<value_type, extents_type, default_layout>`. The result preserves the
view's extents type, including static extents and mixed static/dynamic
extents; its elements are stored independently in the default layout.

`gslice_view` and `indirect_view` values are created by array slicing
operations. Their mdspan descriptors and indirect accessors are internal
representation details and are not public constructor inputs. Copying, moving
and assigning existing view handles remain supported.

<a id="reductions"></a>
## Reductions

`ndarray`, `gslice_view`, `indirect_view`, `mask_view`, and value expressions
provide whole-array reductions (`sum`, `min`, `max`, `prod`, `mean`, `var`,
`std`, `any`, `all`, `argmin`, and `argmax`). Reductions traverse their inputs
directly; views and expressions do not need to be evaluated into a temporary
array first. Axis-based reductions are not part of this API.

- `mean` returns a floating-point result for integral inputs. `var` uses
  population variance (`ddof = 0`); complex input produces real variance and
  standard deviation.
- Empty `sum` and `min` / `max` return the existing value-initialized result,
  while empty `prod` is `1`.
- `mean`, `var`, `std`, `argmin`, and `argmax` throw `std::runtime_error` when
  no elements are available to reduce.
- `argmin` and `argmax` return the first matching index in `flat_unchecked()`
  order: C-order for `layout_right` and F-order for `layout_left`. This
  layout-aware order differs from NumPy's fixed C-order flat indices. Existing
  complex ordering and NaN comparison behavior are retained rather than made
  NumPy-compatible.
- `any` and `all` treat nonzero values as true and return `bool`. Empty inputs
  follow the logical identities: `any` is false and `all` is true.
- `bvec`, `bmat`, and `bcube` are dynamic `unsigned char` arrays intended for
  logical values; zero means false and nonzero means true.

## Indexing and Slicing

Element access supports multidimensional, physical linear, and logical flattened indexing, with checked and unchecked forms.

| Access | Checked | Unchecked |
|---|---|---|
| multidimensional | `A(i, j, ...)` | `A[i, j, ...]` (C++23 TODO) |
| physical linear | `A.at(i)` | `A[i]` |
| logical flattened | `A.flat(i)` | `A.flat_unchecked(i)` |

<br><br>

Selection is divided into basic slicing, fancy indexing, and mask indexing.

| Operation | Selectors | Direct syntax | Packaged syntax | Result |
|---|---|---|---|---|
| basic slicing | integer, `slice`, `full_extent`, native `submdspan` selectors | `A(...)` | `A[gslice(...)]` | `gslice_view` |
| fancy indexing | basic slicing + `uvec` | `A(...)` or `A[uvec]` | `A[indirect(...)]` | `indirect_view` |
| mask indexing | boolean mask | - | `A[mask]` | `mask_view` |

<br><br>

<a id="element-access"></a>
### Element access via `()`, `[]`, `at()` and `flat()/flat_unchecked()`

Provides three ways to access individual elements: multidimensional indexing, physical linear indexing, and logical flattened indexing.

| | |
|---|---|
| **`(i, j, ...)`** | Checked multidimensional access using one index per dimension. |
| **`[i, j, ...]` (C++23 TODO)** | Unchecked multidimensional access using one index per dimension. |
| **`.at(i)`** | Checked physical linear access at index `i`. Throws `std::out_of_range` if `i` is out of range (when exceptions are enabled). |
| **`[i]`** | Unchecked physical linear access at index `i`. |
| **`.flat(i)`** | Checked logical flattened access at index `i`, following the default layout independently of physical storage. Throws `std::out_of_range` if `i` is out of range (when exceptions are enabled). |
| **`.flat_unchecked(i)`** | Unchecked logical flattened access at index `i`, following the default layout independently of physical storage. |

View handles use shallow const semantics, like `std::mdspan` and `std::span`: a
`const` view object can still modify the elements it references. Use a view
with a `const` element type, such as the views obtained from a `const ndarray`,
for read-only access.

### Error handling

Invalid public API input is reported with exceptions: checked indexing,
out-of-range indices, invalid slices or ranges, mask-size mismatches, and shape
mismatches throw `std::out_of_range` or `std::invalid_argument`. Defining
`NUMCXX_NO_DEBUG` disables internal assertions only; it does not disable input
validation. With `NUMCXX_NO_EXCEPTIONS`, reported errors terminate through the
configured failure handler instead.

<a id="slice-def"></a>
### `slice`

- `slice` describes a range of elements in one dimension using `start`, `stop`, and `step`.
- Slicing follows NumPy conventions: start is included, stop is excluded, negative indices count from the end, and a negative step selects elements in reverse order.

- Forms:
  - `slice()` - select the whole dimension.
  - `slice(start, stop)` - select from `start` up to, but not including, `stop`.
  - `slice(start, stop, step)` - select every `step`-th element from `start` up to, but not including `stop`.

- Common slices:

  | NumCxx | Equivalent notation | Meaning |
  |---|---|---|
  | `slice()` | `[:]` | all elements |
  | `slice(1, 5)` | `[1:5]` | elements 1 through 4 |
  | `slice(0, 10, 2)` | `[0:10:2]` | every second element |
  | `slice(-3, {})` | `[-3:]` | the last three elements |
  | `slice({}, 5)` | `[:5]` | from the beginning up to, but not including, element 5 |
  | `slice(2, {})` | `[2:]` | from element 2 to the end |
  | `slice({}, {}, 2)` | `[::2]` | every second element |
  | `slice({}, {}, -1)` | `[::-1]` | all elements in reverse order |

- Missing `start` and `stop` values are written as `{}` or `std::nullopt`.

<a id="gslice-view-def"></a>
### Basic slicing

- Slicing selects ranges and reduces dimensions using `()`, or equivalently by packaging the same selectors in `gslice(...)` and passing it to `[]`.
- Each selector applies to one dimension:
  - an integer selects one element and removes that dimension;
  - a `slice` selects a range and retains that dimension;
  - `full_extent` selects the whole dimension;
  - a two-element pair-like value such as `std::array<int, 2>{1, 4}` selects the forward range `[1, 4)`;
  - native `extent_slice` and `range_slice` select forward strided ranges.
- Prefer `full_extent` over `slice()` in native-style code: both select the
  whole dimension.
- `slice` is the NumPy-style high-level selector: it supports negative bounds,
  clamping and negative steps. Native selectors are forward-only and follow
  strict `submdspan` semantics; they do not clamp or reverse. For example, a
  `std::pair{1, 4}` matches `slice(1, 4)` only for a non-negative, in-bounds
  forward range.
- Trailing dimensions may be omitted and are selected in full.
- If every dimension is indexed by an integer, the result is an element; see #element-access.

- Examples:
<br><br>

      dmat A(4, 5);

      auto row  = A(1, full_extent);
      auto rows = A(slice(1, 3), full_extent);
      auto cols = A(full_extent, slice(0, 5, 2));

<br><br>

- The same selections can be packaged with `gslice(...)`:

      auto rows = A[gslice(slice(1, 3), full_extent)];

  which is equivalent to:

      auto rows = A(slice(1, 3), full_extent);

<a id="native-selectors"></a>
### Native mdspan selectors

In addition to `slice`, NumCxx accepts the selector family supported by
`submdspan`:

- scalar integer indices, including integral-constant-like values;
- `full_extent`;
- `numcxx::extent_slice<Offset, Extent, Stride>{offset, count, stride}`;
- `numcxx::range_slice<First, Last, Stride>{first, last, stride}` for the
  half-open, forward, strided range `[first, last)`;
- pair-like types with `std::tuple_size == 2`: `std::pair`,
  `std::array<T, 2>`, `std::tuple<T, U>`, and other tuple-like types
  providing the standard tuple protocol.

`extent_slice` and `range_slice` are the native mdspan types re-exported in
the `numcxx` namespace. Native selectors use strict forward semantics:
negative range bounds, zero/negative strides, reversed ranges and
out-of-bounds selections are rejected instead of being clamped. Native
selectors compose with NumCxx views, including reversed views and indirect
views, in the current view's logical coordinate system. NumCxx keeps only the
forward selection as an `extent_slice` and stores reversal separately in the
view metadata. Integral-constant-like values are accepted; an `extent_slice`
preserves its static extent and stride types.

NumCxx's scalar integer lookup still supports negative indices as a documented
NumPy-style extension; native range selectors do not. `bool` is not accepted as
a scalar index; boolean values remain reserved for mask and boolean-expression
semantics.

<a id="indirect-view-def"></a>
### Fancy indexing

- Fancy indexing selects elements using discrete indices, or combines discrete indices with basic slicing.
- Use `indirect(...)` to specify the selection:
  - an integer selects one element and removes that dimension;
  - one or more index vectors select elements at the specified indices and retain those dimensions;
  - a `slice` selects a range and retains that dimension;
  - `full_extent` selects the whole dimension.
- Native `submdspan` selectors, including `extent_slice`, `range_slice` and
  two-element pair-like values, may also be mixed with index vectors.
- Indices in an index vector are selected in the order given.
- Multiple index vectors use outer indexing: every selected position on one axis
  is combined with every selected position on the other indexed axes.
- Missing trailing selectors default to `full_extent`. Indexing an indirect view
  again composes the selection relative to that view's logical coordinates.
- The selection can be passed directly to `()`, or packaged in `indirect(...)` and passed to `[]`.
- A single `uvec` can also be passed directly to `[]`, as in `view[uvec{...}]`.
  This works for both `ndarray` and `gslice_view` and returns an `indirect_view`.
  Mixed indexed selections use `()` directly or `indirect(...)` with `[]`.

<br><br>

- Examples:
<br><br>

      dmat A(4, 5);

      uvec indices = {0, 2};

      auto rows  = A(indices, full_extent);
      auto cols  = A(full_extent, indices);
      auto mixed = A(indices, slice(1, 4));
      auto block = A(uvec{0, 2}, uvec{1, 3});

<br><br>

- The same selections can be packaged with `indirect(...)`:
<br><br>

      auto rows = A[indirect(indices, full_extent)];

  which is equivalent to:

      auto rows = A(indices, full_extent);

- Multiple index vectors form a Cartesian product, so `block` has shape
      `(2, 2)`. A later selection such as
      `auto refined = block(uvec{1}, full_extent);` is relative to `block` and does
      not change it.

<a id="mask-view-def"></a>
### Mask indexing

- Mask indexing selects elements for which a boolean mask is `true`.
- Use `[mask]` to apply a boolean expression or boolean array to an array.
- The mask must have the same number of elements as the array.
- Selected elements are returned as a one-dimensional `mask_view`, in logical flattened order.

<br><br>

- Examples:
<br><br>

      dmat A(4, 5);

      auto positive = A[A > 0.0];

<br><br>

- A boolean array can also be used as the mask:
<br><br>

      bmat mask(4, 5);
      auto selected = A[mask];
