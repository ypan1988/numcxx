#include "numcxx.h"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
constexpr std::size_t kSmallSize = 256;
constexpr std::size_t kCacheSize = 4096;
constexpr std::size_t kMediumSize = 65536;
constexpr std::size_t kLargeSize = 1048576;

void InitializeVector(numcxx::dvec &v, std::size_t modulus, double offset,
                      double scale) {
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = offset + static_cast<double>(i % modulus) * scale;
}

void BM_ET_Add2_Raw(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);

  for (auto _ : state) {
    const double *pa = a.data();
    const double *pb = b.data();
    double *pr = result.data();
    for (std::size_t i = 0; i < size; ++i)
      pr[i] = pa[i] + pb[i];
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Add2_NumCxx(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);

  for (auto _ : state) {
    result = a + b;
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Add3_Raw(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);

  for (auto _ : state) {
    const double *pa = a.data();
    const double *pb = b.data();
    const double *pc = c.data();
    double *pr = result.data();
    for (std::size_t i = 0; i < size; ++i)
      pr[i] = pa[i] + pb[i] + pc[i];
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Add3_NumCxx(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);

  for (auto _ : state) {
    result = a + b + c;
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Add5_Raw(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), d(size), e(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);
  InitializeVector(d, 79, 4.0, 0.04);
  InitializeVector(e, 73, 5.0, 0.05);

  for (auto _ : state) {
    const double *pa = a.data();
    const double *pb = b.data();
    const double *pc = c.data();
    const double *pd = d.data();
    const double *pe = e.data();
    double *pr = result.data();
    for (std::size_t i = 0; i < size; ++i)
      pr[i] = pa[i] + pb[i] + pc[i] + pd[i] + pe[i];
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Add5_NumCxx(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), d(size), e(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);
  InitializeVector(d, 79, 4.0, 0.04);
  InitializeVector(e, 73, 5.0, 0.05);

  for (auto _ : state) {
    result = a + b + c + d + e;
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Complex_Raw(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), d(size);
  numcxx::dvec e(size), f(size), g(size), h(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);
  InitializeVector(d, 79, 4.0, 0.04);
  InitializeVector(e, 73, 5.0, 0.05);
  InitializeVector(f, 71, 6.0, 0.06);
  InitializeVector(g, 67, 7.0, 0.07);
  InitializeVector(h, 61, 8.0, 0.08);

  for (auto _ : state) {
    const double *pa = a.data();
    const double *pb = b.data();
    const double *pc = c.data();
    const double *pd = d.data();
    const double *pe = e.data();
    const double *pf = f.data();
    const double *pg = g.data();
    const double *ph = h.data();
    double *pr = result.data();
    for (std::size_t i = 0; i < size; ++i)
      pr[i] = (pa[i] + pb[i]) * (pc[i] - pd[i])
            + (pe[i] + pf[i]) * (pg[i] - ph[i]);
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_ET_Complex_NumCxx(benchmark::State &state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  numcxx::dvec a(size), b(size), c(size), d(size);
  numcxx::dvec e(size), f(size), g(size), h(size), result(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);
  InitializeVector(d, 79, 4.0, 0.04);
  InitializeVector(e, 73, 5.0, 0.05);
  InitializeVector(f, 71, 6.0, 0.06);
  InitializeVector(g, 67, 7.0, 0.07);
  InitializeVector(h, 61, 8.0, 0.08);

  for (auto _ : state) {
    result = (a + b) * (c - d) + (e + f) * (g - h);
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void ValidatePair(const std::string &name, const numcxx::dvec &raw,
                  const numcxx::dvec &et) {
  if (raw.size() != et.size())
    throw std::runtime_error(name + ": output sizes differ");

  constexpr double tolerance = 1e-12;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const double diff = std::abs(raw[i] - et[i]);
    const double scale = std::max(std::abs(raw[i]), std::abs(et[i]));
    if (!std::isfinite(raw[i]) || !std::isfinite(et[i]) ||
        diff > tolerance * (1.0 + scale))
      throw std::runtime_error(name + ": raw C++ and NumCxx results differ");
  }
}

void ValidateAllExpressions() {
  constexpr std::size_t size = kCacheSize;
  numcxx::dvec a(size), b(size), c(size), d(size);
  numcxx::dvec e(size), f(size), g(size), h(size);
  InitializeVector(a, 97, 1.0, 0.01);
  InitializeVector(b, 89, 2.0, 0.02);
  InitializeVector(c, 83, 3.0, 0.03);
  InitializeVector(d, 79, 4.0, 0.04);
  InitializeVector(e, 73, 5.0, 0.05);
  InitializeVector(f, 71, 6.0, 0.06);
  InitializeVector(g, 67, 7.0, 0.07);
  InitializeVector(h, 61, 8.0, 0.08);

  numcxx::dvec raw(size), et(size);
  for (std::size_t i = 0; i < size; ++i)
    raw[i] = a[i] + b[i];
  et = a + b;
  ValidatePair("Add2", raw, et);

  for (std::size_t i = 0; i < size; ++i)
    raw[i] = a[i] + b[i] + c[i];
  et = a + b + c;
  ValidatePair("Add3", raw, et);

  for (std::size_t i = 0; i < size; ++i)
    raw[i] = a[i] + b[i] + c[i] + d[i] + e[i];
  et = a + b + c + d + e;
  ValidatePair("Add5", raw, et);

  for (std::size_t i = 0; i < size; ++i)
    raw[i] = (a[i] + b[i]) * (c[i] - d[i])
           + (e[i] + f[i]) * (g[i] - h[i]);
  et = (a + b) * (c - d) + (e + f) * (g - h);
  ValidatePair("Complex", raw, et);
}

} // namespace

int main(int argc, char **argv) {
  ValidateAllExpressions();

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv))
    return 1;

  benchmark::RegisterBenchmark("BM_ET_Add2_Raw", BM_ET_Add2_Raw)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Add2_NumCxx", BM_ET_Add2_NumCxx)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Add3_Raw", BM_ET_Add3_Raw)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Add3_NumCxx", BM_ET_Add3_NumCxx)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Add5_Raw", BM_ET_Add5_Raw)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Add5_NumCxx", BM_ET_Add5_NumCxx)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Complex_Raw", BM_ET_Complex_Raw)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);
  benchmark::RegisterBenchmark("BM_ET_Complex_NumCxx", BM_ET_Complex_NumCxx)
      ->Arg(kSmallSize)->Arg(kCacheSize)->Arg(kMediumSize)->Arg(kLargeSize)
      ->Repetitions(10)->ReportAggregatesOnly(true)->Unit(benchmark::kMicrosecond);

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
