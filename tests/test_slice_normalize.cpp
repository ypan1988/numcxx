#include "numcxx.h"
#include <gtest/gtest.h>
#include <limits>

using numcxx::slice;

TEST(SliceNormalizeTest, FullSlice) {
  constexpr slice s;
  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, FullReverseSlice) {
  constexpr slice s({}, {}, -1);
  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ForwardSlice) {
  constexpr slice s(2, 8);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 2);
  static_assert(ns.extent == 6);
  static_assert(ns.stride == 1);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, ForwardSliceWithStride) {
  constexpr slice s(0, 10, 2);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 2);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, ReverseSlice) {
  constexpr slice s(8, 2, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 3);
  static_assert(ns.extent == 6);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ReverseSliceWithStride) {
  constexpr slice s(8, 2, -2);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 4);
  static_assert(ns.extent == 6);
  static_assert(ns.stride == 2);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, FullReverseSliceWithStride) {
  constexpr slice s({}, {}, -2);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 1);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 2);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, EmptyForwardSlice) {
  constexpr slice s(8, 2);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 8);
  static_assert(ns.extent == 0);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, EmptyReverseSlice) {
  constexpr slice s(2, 8, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 2);
  static_assert(ns.extent == 0);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, EqualBoundsForward) {
  constexpr slice s(5, 5);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.extent == 0);
}

TEST(SliceNormalizeTest, EqualBoundsReverse) {
  constexpr slice s(5, 5, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.extent == 0);
}

TEST(SliceNormalizeTest, ReverseNegativeIndices) {
  constexpr slice s(-1, -5, -2);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 7);
  static_assert(ns.extent == 4);
  static_assert(ns.stride == 2);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ClipStartLow) {
  constexpr slice s(-100, 5);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 5);
  static_assert(ns.stride == 1);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, ClipStopHigh) {
  constexpr slice s(5, 100);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 5);
  static_assert(ns.extent == 5);
  static_assert(ns.stride == 1);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, ClipBothSides) {
  constexpr slice s(-100, 100);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(!ns.reversed);
}

TEST(SliceNormalizeTest, ReverseClipStartHigh) {
  constexpr slice s(100, {}, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ReverseClipStopLow) {
  constexpr slice s({}, -100, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ReverseClipBothSides) {
  constexpr slice s(100, -100, -1);

  constexpr auto ns = s.normalize(10);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 10);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, EmptyDimension) {
  constexpr slice s({}, {}, -1);

  constexpr auto ns = s.normalize(0);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 0);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, EmptyDimensionWithStride) {
  constexpr slice s({}, {}, -2);

  constexpr auto ns = s.normalize(0);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 0);
  static_assert(ns.stride == 2);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ReverseExplicitMinusOneStop) {
  constexpr slice s({}, -1, -1);
  constexpr auto ns = s.normalize(10);

  static_assert(ns.extent == 0);
}

TEST(SliceNormalizeTest, ReverseStartBelowBeginningIsEmpty) {
  constexpr slice s(-100, {}, -1);
  constexpr auto ns = s.normalize(5);

  static_assert(ns.offset == 0);
  static_assert(ns.extent == 0);
  static_assert(ns.stride == 1);
  static_assert(ns.reversed);
}

TEST(SliceNormalizeTest, ReverseStartBoundary) {
  constexpr auto below = slice(-6, {}, -1).normalize(5);
  static_assert(below.offset == 0);
  static_assert(below.extent == 0);
  static_assert(below.reversed);

  constexpr auto first_only = slice(-5, {}, -1).normalize(5);
  static_assert(first_only.offset == 0);
  static_assert(first_only.extent == 1);
  static_assert(first_only.reversed);

  constexpr auto both_below = slice(-100, -100, -1).normalize(5);
  static_assert(both_below.offset == 0);
  static_assert(both_below.extent == 0);
  static_assert(both_below.reversed);
}

TEST(SliceNormalizeTest, MinimumStepStrideDoesNotOverflow) {
  using index_type = numcxx::index_type;
  using size_type = numcxx::size_type;

  constexpr index_type step = std::numeric_limits<index_type>::min();
  constexpr size_type expected_stride = static_cast<size_type>(-(step + 1)) + 1;
  constexpr auto ns = slice({}, {}, step).normalize(5);

  static_assert(ns.stride == expected_stride);
  static_assert(ns.offset == 4);
  static_assert(ns.extent == 5);
  static_assert(ns.reversed);
}
