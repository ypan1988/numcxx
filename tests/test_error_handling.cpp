#include "numcxx.h"
#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <utility>

#ifdef NUMCXX_NO_DEBUG
TEST(ErrorHandlingTest, AssertDoesNothingInRelease) {
  // In release mode, assertion should not abort
  NUMCXX_ASSERT(false, "this should not crash in release");
  SUCCEED(); // If we reach here, it's fine
}
#endif

#ifndef NUMCXX_NO_EXCEPTIONS
TEST(ErrorHandlingTest, ThrowThrowsException) {
  EXPECT_THROW(NUMCXX_THROW(std::runtime_error, "test error"), std::runtime_error);
}
#endif

TEST(ErrorHandlingTest, InvalidSliceStepThrows) {
  numcxx::dvec a = {1, 2, 3, 4, 5};
  EXPECT_THROW((void)a(numcxx::slice{{}, {}, 0}), std::invalid_argument);

  auto view = a(numcxx::slice{0, 4});
  EXPECT_THROW((void)view(numcxx::slice{{}, {}, 0}), std::invalid_argument);

  numcxx::dmat m(2, 3);
  auto indirect = m[numcxx::indirect(numcxx::full_extent, numcxx::uvec{0, 1})];
  EXPECT_THROW((void)indirect(numcxx::slice{{}, {}, 0}, numcxx::full_extent), std::invalid_argument);
}

TEST(ErrorHandlingTest, InvalidPairRangesThrow) {
  numcxx::dmat a(2, 3);
  EXPECT_THROW((void)a(std::pair{-1, 2}, numcxx::full_extent), std::invalid_argument);
  EXPECT_THROW((void)a(numcxx::full_extent, std::pair{2, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(numcxx::full_extent, std::pair{0, 4}), std::invalid_argument);

  auto indirect = a[numcxx::indirect(numcxx::full_extent, numcxx::uvec{0, 1})];
  EXPECT_THROW((void)indirect(std::pair{1, 0}, numcxx::full_extent), std::invalid_argument);
  EXPECT_THROW((void)indirect(numcxx::full_extent, std::pair{-1, 2}), std::invalid_argument);
}

TEST(ErrorHandlingTest, MaskSizeMismatchThrows) {
  numcxx::dvec a = {1, 2, 3, 4, 5};
  // The lazy expression references its source view, so keep that view alive.
  auto wrong_source = a(numcxx::slice{0, 3});
  auto wrong = wrong_source > 2.0;
  EXPECT_THROW((void)a[wrong], std::invalid_argument);

  auto view = a(numcxx::slice{0, 4});
  EXPECT_THROW((void)view[wrong], std::invalid_argument);
}

TEST(ErrorHandlingTest, IndirectIndexOutOfRangeThrows) {
  numcxx::dvec a = {1, 2, 3};
  EXPECT_THROW((void)a[numcxx::uvec{3}], std::out_of_range);

  auto indirect = a[numcxx::uvec{0, 2}];
  EXPECT_THROW((void)indirect[numcxx::uvec{2}], std::out_of_range);
}

TEST(ErrorHandlingTest, InvalidNativeSelectorsThrow) {
  using extent_selector = numcxx::extent_slice<numcxx::size_type, numcxx::size_type, numcxx::size_type>;
  using range_selector = numcxx::range_slice<numcxx::size_type, numcxx::size_type, numcxx::size_type>;
  numcxx::dvec a = {0, 1, 2, 3, 4};

  EXPECT_THROW((void)a(extent_selector{0, 2, 0}), std::invalid_argument);
  EXPECT_THROW((void)a(extent_selector{0, 4, 2}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{3, 2, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{0, 3, 0}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{0, 6, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(std::array<int, 2>{0, 6}), std::invalid_argument);

  auto reversed = a(numcxx::slice{{}, {}, -1});
  EXPECT_THROW((void)reversed(extent_selector{0, 4, 2}), std::invalid_argument);
}
