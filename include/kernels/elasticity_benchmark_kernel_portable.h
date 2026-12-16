// The portable Kokkos linear elasticity kernel of the dealii-X benchmarks
// (elasticity_kernels/include/kokkos_kernels/linear_elasticity.hpp, commit
// ea7b132, LinearElasticity::Parallel::Kokkos_LinearElasticityOperator), the
// successor of kernels/elasticity_benchmark_kernel.h. Data layouts, Access and
// Stress as there. Compared to the old kernel:
//  - the three components swept together, as one packet per point in shared
//    memory (16 bytes for float, one 128-bit access; 24 bytes for double),
//    not one component after the other: fewer barriers per batch,
//  - rows of 4 or 8 points padded by one against bank conflicts,
//  - elements per batch at compile time: the most active lanes per warp,
//    then <= 16 KB shared memory, <= 28 KB (two packet buffers),
//  - persistent teams (default_n_teams()),
//  - a compact path (5 scalar buffers) where two packet buffers exceed 28 KB.
// Changes to the benchmark: templated on nm <= nq (benchmark: nm = nq - 1),
// Access and Stress as in elasticity_benchmark_kernel.h, Path to force one of
// the two paths (tests), and on a host backend teams of one thread, the
// thread-indexed blocks as loops over the threads of the team and the values
// kept in registers between barriers in shared memory.

#ifndef kernels_elasticity_benchmark_kernel_portable_h
#define kernels_elasticity_benchmark_kernel_portable_h

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "kernels/elasticity_benchmark_kernel.h"

namespace Benchmark
{
  namespace PortableKernel
  {
    // the three components of a point: float padded to 16 bytes, double packed
    template <typename T, bool pad = (sizeof(T) == 4u)>
    struct Vec3
    {
      T v[3];
    };

    template <typename T>
    struct alignas(16) Vec3<T, true>
    {
      T v[3];
      T pad;
    };

    // rows of 4 or 8 points padded by one against bank conflicts
    constexpr unsigned int
    row_stride(const unsigned int nq)
    {
      return (nq % 4u == 0u) ? nq + 1u : nq;
    }

    // the benchmark's rule: at most maxBlockSize threads and 28 KB of shared
    // memory; the most active lanes per warp, ties to <= 16 KB
    template <typename T>
    constexpr unsigned int
    elements_per_batch(const unsigned int nq, const unsigned int maxBlockSize)
    {
      const unsigned int    nq2       = nq * nq;
      const unsigned int    byThreads = (maxBlockSize >= nq2) ? (maxBlockSize / nq2) : 1u;
      const std::size_t     dbBytes   = static_cast<std::size_t>(nq2) * sizeof(T);
      const std::size_t     elemBytes = 2u * nq * nq * row_stride(nq) * sizeof(Vec3<T>);
      constexpr std::size_t maxBudget = 28672u;
      const std::size_t     budget    = (maxBudget > dbBytes) ? (maxBudget - dbBytes) : 0u;
      const unsigned int    byScratch = static_cast<unsigned int>(budget / elemBytes);
      const unsigned int    maxB      = (byScratch < byThreads) ? byScratch : byThreads;
      if (maxB <= 1u)
        return 1u;

      constexpr std::size_t quarterBudget = 16000u;
      unsigned int          bestB         = 1u;
      unsigned int          bestNum       = nq2;
      unsigned int          bestDen       = ((nq2 + 31u) / 32u) * 32u;
      for (unsigned int b = 1u; b <= maxB; ++b)
        {
          const unsigned int active = b * nq2;
          const unsigned int padded = ((active + 31u) / 32u) * 32u;
          const bool         fitsQ  = (dbBytes + b * elemBytes <= quarterBudget);
          const bool         bestQ  = (dbBytes + bestB * elemBytes <= quarterBudget);
          if (active * bestDen > bestNum * padded ||
              (active * bestDen == bestNum * padded && (fitsQ || !bestQ)))
            {
              bestB   = b;
              bestNum = active;
              bestDen = padded;
            }
        }
      return bestB;
    }

    enum class Path
    {
      automatic,
      fast,
      compact
    };
  } // namespace PortableKernel



  template <typename T,
            const unsigned int nm,
            const unsigned int nq,
            typename Stress                   = LinearElasticStress<T>,
            PortableKernel::Path path         = PortableKernel::Path::automatic,
            const unsigned int   maxBlockSize = 128u>
  class PortableLinearElasticityKernel
  {
  public:
    static_assert(nm >= 1 && nm <= nq, "the kernel needs 1 <= nm <= nq");

    using View = Kokkos::View<T *>;
    using Pkt  = PortableKernel::Vec3<T>;

    static constexpr unsigned int ncomp    = 3;
    static constexpr unsigned int nm2      = nm * nm;
    static constexpr unsigned int nq2      = nq * nq;
    static constexpr unsigned int nq3      = nq * nq * nq;
    static constexpr unsigned int nqStride = PortableKernel::row_stride(nq);

    static constexpr unsigned int nelmtPerBatch =
      PortableKernel::elements_per_batch<T>(nq, maxBlockSize);
    // threads of a team on the device
    static constexpr unsigned int teamSize = nelmtPerBatch * nq2;

    static constexpr std::size_t fastBytes =
      nq2 * sizeof(T) + 2u * nq * nelmtPerBatch * nq * nqStride * sizeof(Pkt);
    static constexpr bool fast_path =
      path == PortableKernel::Path::fast ||
      (path == PortableKernel::Path::automatic && fastBytes <= 28672u);
    // the derivative rows of a thread in registers
    static constexpr bool preload_dbasis = nq * sizeof(T) <= 24u;

    // teams of one thread on a host backend
    static constexpr bool one_thread_per_team =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

    // values per thread kept between barriers (fast: fluxes r and t of the
    // three components; compact: fluxes r of three, s and t of two)
    static constexpr unsigned int n_kept = (fast_path ? 6u : 7u) * nq;

    using ExecSpace     = Kokkos::DefaultExecutionSpace;
    using ScratchSpace  = typename ExecSpace::scratch_memory_space;
    using Unmanaged     = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using ScratchDbasis = Kokkos::View<T[nq][nq], Kokkos::LayoutRight, ScratchSpace, Unmanaged>;
    using ScratchPkt    = Kokkos::
      View<Pkt[nq][nelmtPerBatch][nq][nqStride], Kokkos::LayoutRight, ScratchSpace, Unmanaged>;
    using ScratchVec = Kokkos::
      View<T[ncomp][nq][nelmtPerBatch][nq][nqStride], Kokkos::LayoutRight, ScratchSpace, Unmanaged>;
    using ScratchScalar = Kokkos::
      View<T[nq][nelmtPerBatch][nq][nqStride], Kokkos::LayoutRight, ScratchSpace, Unmanaged>;
    using ScratchKept  = Kokkos::View<T *, ScratchSpace, Unmanaged>;
    using Policy       = Kokkos::TeamPolicy<ExecSpace>;
    using Member       = typename Policy::member_type;
    using GeometryView = Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

    static unsigned int
    default_elements_per_batch()
    {
      return nelmtPerBatch;
    }

    PortableLinearElasticityKernel(const std::size_t     nelmt,
                                   const std::vector<T> &basis,
                                   const std::vector<T> &dbasis,
                                   const Stress         &stress)
      : nelmt(nelmt)
      , nbatches((nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
      , d_dbasis(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_dbasis"), nq * nq)
      , stress(stress)
    {
      if (basis.size() != nm * nq || dbasis.size() != nq * nq)
        throw std::invalid_argument(
          "PortableLinearElasticityKernel: wrong size of the 1D shape data");

      for (unsigned int i = 0u; i < nm * nq; ++i)
        c_basis[i] = basis[i];
      for (unsigned int i = 0u; i < nq * nq; ++i)
        c_dbasis[i] = dbasis[i];

      const auto host = Kokkos::create_mirror_view(d_dbasis);
      for (unsigned int i = 0u; i < nq * nq; ++i)
        host(i) = dbasis[i];
      Kokkos::deep_copy(d_dbasis, host);
    }

    void
    set_stress(const Stress &new_stress)
    {
      stress = new_stress;
    }

    // the element-local arrays of ElementAccess are padded to whole batches;
    // the elements beyond nelmt are neither read nor written
    std::size_t
    n_elements_padded() const
    {
      return nbatches * nelmtPerBatch;
    }

    std::size_t
    n_batches() const
    {
      return nbatches;
    }

    unsigned int
    elements_per_batch() const
    {
      return nelmtPerBatch;
    }

    unsigned int
    team_size() const
    {
      return one_thread_per_team ? 1 : teamSize;
    }

    // the benchmark's persistent teams: one per batch up to 2048 batches,
    // else one per four batches, at least 2048
    unsigned int
    default_n_teams() const
    {
      constexpr std::size_t minBlocks = 2048u;
      if (nbatches <= minBlocks)
        return static_cast<unsigned int>(nbatches);
      const std::size_t amortized = (nbatches + 3u) / 4u;
      return static_cast<unsigned int>(amortized > minBlocks ? amortized : minBlocks);
    }

    // out = A in on the element-local arrays of ElementAccess
    void
    apply(const View &d_G, const View &d_in, const View &d_out, const unsigned int numBlocks) const
    {
      apply(d_G, ElementAccess<T, nm>{d_in, d_out, n_elements_padded()}, numBlocks);
    }

    // the functor of the kernel, public for nvcc
    template <typename Access>
    struct Functor
    {
      std::size_t               nelmt;
      std::size_t               nbatches;
      Kokkos::Array<T, nm * nq> c_basis;
      Kokkos::Array<T, nq * nq> c_dbasis;
      View                      d_dbasis;
      GeometryView              d_G;
      Access                    access;
      Stress                    stress;

      // the fluxes c (rows) in the reference directions d (columns) at one point
      KOKKOS_INLINE_FUNCTION void
      fluxes(const T (&du)[3][3], const T (&J)[3][3], const T wdetJ, T (&f)[3][3]) const
      {
        T grad[3][3];
        for (unsigned int c = 0u; c < 3u; ++c)
          for (unsigned int a = 0u; a < 3u; ++a)
            grad[c][a] = du[0][c] * J[0][a] + du[1][c] * J[1][a] + du[2][c] * J[2][a];

        T P[3][3];
        stress(grad, P);
        for (unsigned int c = 0u; c < 3u; ++c)
          for (unsigned int a = 0u; a < 3u; ++a)
            P[c][a] *= wdetJ;

        for (unsigned int c = 0u; c < 3u; ++c)
          for (unsigned int d = 0u; d < 3u; ++d)
            f[c][d] = P[c][0] * J[d][0] + P[c][1] * J[d][1] + P[c][2] * J[d][2];
      }

      KOKKOS_INLINE_FUNCTION void
      geometry(const std::size_t g_base, T &wdetJ, T (&J)[3][3]) const
      {
        wdetJ = d_G(g_base);
        for (unsigned int d = 0u; d < 3u; ++d)
          for (unsigned int a = 0u; a < 3u; ++a)
            J[d][a] = d_G(g_base + (1u + 3u * d + a) * nq3);
      }

      KOKKOS_INLINE_FUNCTION void
      operator()(const Member &team) const
      {
        ScratchDbasis s_D(team.team_scratch(0));

        const unsigned int rank = team.team_rank();
        const unsigned int step = team.team_size();

        for (unsigned int idx = rank; idx < nq2; idx += step)
          s_D(idx / nq, idx % nq) = d_dbasis(idx);
        team.team_barrier();

        if constexpr (fast_path)
          {
            ScratchPkt  s_u(team.team_scratch(0));
            ScratchPkt  s_w(team.team_scratch(0));
            ScratchKept s_kept(team.team_scratch(0), one_thread_per_team ? teamSize * n_kept : 1u);
            for (std::size_t eb = team.league_rank(); eb < nbatches; eb += team.league_size())
              {
                fast_batch(team, eb, s_D, s_u, s_w, s_kept);
                if (eb + team.league_size() < nbatches)
                  team.team_barrier();
              }
          }
        else
          {
            ScratchVec    s_u(team.team_scratch(0));
            ScratchScalar s_rqs(team.team_scratch(0));
            ScratchScalar s_rqt(team.team_scratch(0));
            ScratchKept s_kept(team.team_scratch(0), one_thread_per_team ? teamSize * n_kept : 1u);
            for (std::size_t eb = team.league_rank(); eb < nbatches; eb += team.league_size())
              {
                compact_batch(team, eb, s_D, s_u, s_rqs, s_rqt, s_kept);
                if (eb + team.league_size() < nbatches)
                  team.team_barrier();
              }
          }
      }

      // values of thread tid kept between barriers: registers on the device,
      // shared memory on a host backend
      KOKKOS_INLINE_FUNCTION void
      store(const ScratchKept &s_kept,
            const unsigned int tid,
            const unsigned int offset,
            const T (&r)[nq]) const
      {
        if constexpr (one_thread_per_team)
          {
            for (unsigned int p = 0u; p < nq; ++p)
              s_kept(tid * n_kept + offset * nq + p) = r[p];
          }
      }

      KOKKOS_INLINE_FUNCTION void
      load(const ScratchKept &s_kept,
           const unsigned int tid,
           const unsigned int offset,
           T (&r)[nq]) const
      {
        if constexpr (one_thread_per_team)
          {
            for (unsigned int p = 0u; p < nq; ++p)
              r[p] = s_kept(tid * n_kept + offset * nq + p);
          }
      }

      KOKKOS_INLINE_FUNCTION void
      fast_batch(const Member        &team,
                 const std::size_t    eb,
                 const ScratchDbasis &s_D,
                 const ScratchPkt    &s_u,
                 const ScratchPkt    &s_w,
                 const ScratchKept   &s_kept) const
      {
        const unsigned int rank  = team.team_rank();
        const unsigned int step  = team.team_size();
        const std::size_t  first = eb * nelmtPerBatch;
        const unsigned int n_e   = (nelmtPerBatch < nelmt - first) ?
                                     nelmtPerBatch :
                                     static_cast<unsigned int>(nelmt - first);

        // stage 1, direction 0: gather and interpolate, s_u(p, e, j, k)
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e = tid / nm2;
            const unsigned int j = tid % nm2 / nm;
            const unsigned int k = tid % nm;
            if (e < n_e)
              {
                T r_p0[nm], r_p1[nm], r_p2[nm];
#pragma unroll
                for (unsigned int i = 0u; i < nm; ++i)
                  {
                    r_p0[i] = access.read(0, first + e, i, j, k);
                    r_p1[i] = access.read(1, first + e, i, j, k);
                    r_p2[i] = access.read(2, first + e, i, j, k);
                  }
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    Pkt out{};
#pragma unroll
                    for (unsigned int i = 0u; i < nm; ++i)
                      {
                        const T b = c_basis[i * nq + p];
                        out.v[0] += b * r_p0[i];
                        out.v[1] += b * r_p1[i];
                        out.v[2] += b * r_p2[i];
                      }
                    s_u(p, e, j, k) = out;
                  }
              }
          }
        team.team_barrier();

        // direction 1: s_u -> s_w(p, e, q, k)
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int p = tid / (nelmtPerBatch * nm);
            const unsigned int e = tid % (nelmtPerBatch * nm) / nm;
            const unsigned int k = tid % nm;
            if (p < nq && e < n_e)
              {
                Pkt r_q[nm];
#pragma unroll
                for (unsigned int j = 0u; j < nm; ++j)
                  r_q[j] = s_u(p, e, j, k);
#pragma unroll
                for (unsigned int q = 0u; q < nq; ++q)
                  {
                    Pkt out{};
#pragma unroll
                    for (unsigned int j = 0u; j < nm; ++j)
                      {
                        const T b = c_basis[j * nq + q];
                        out.v[0] += b * r_q[j].v[0];
                        out.v[1] += b * r_q[j].v[1];
                        out.v[2] += b * r_q[j].v[2];
                      }
                    s_w(p, e, q, k) = out;
                  }
              }
          }
        team.team_barrier();

        // direction 2: s_w -> s_u(p, e, q, r)
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int p = tid / (nelmtPerBatch * nq);
            const unsigned int e = tid % (nelmtPerBatch * nq) / nq;
            const unsigned int q = tid % nq;
            if (e < n_e)
              {
                Pkt r_r[nm];
#pragma unroll
                for (unsigned int k = 0u; k < nm; ++k)
                  r_r[k] = s_w(p, e, q, k);
#pragma unroll
                for (unsigned int r = 0u; r < nq; ++r)
                  {
                    Pkt out{};
#pragma unroll
                    for (unsigned int k = 0u; k < nm; ++k)
                      {
                        const T b = c_basis[k * nq + r];
                        out.v[0] += b * r_r[k].v[0];
                        out.v[1] += b * r_r[k].v[1];
                        out.v[2] += b * r_r[k].v[2];
                      }
                    s_u(p, e, q, r) = out;
                  }
              }
          }
        team.team_barrier();

        // stage 2: derivatives, stress, fluxes; one thread per pencil (q, r)
        // fluxes r in r_fr, s to s_w, t in r_ft
        T r_fr0[nq], r_fr1[nq], r_fr2[nq];
        T r_ft0[nq], r_ft1[nq], r_ft2[nq];
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e  = tid / nq2;
            const unsigned int qr = tid % nq2;
            const unsigned int q  = qr / nq;
            const unsigned int r  = qr % nq;
            if (e < n_e)
              {
                T r_p0[nq], r_p1[nq], r_p2[nq];
                T r_q[nq], r_r[nq];
#pragma unroll
                for (unsigned int n = 0u; n < nq; ++n)
                  {
                    const Pkt up = s_u(n, e, q, r);
                    r_p0[n]      = up.v[0];
                    r_p1[n]      = up.v[1];
                    r_p2[n]      = up.v[2];
                    if constexpr (preload_dbasis)
                      {
                        r_q[n] = s_D(n, q);
                        r_r[n] = s_D(n, r);
                      }
                  }

                const std::size_t g_elem_base = (first + e) * 10u * nq3 + qr;
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    T wdetJ, J[3][3];
                    geometry(g_elem_base + p * nq2, wdetJ, J);

                    T du[3][3] = {};
#pragma unroll
                    for (unsigned int n = 0u; n < nq; ++n)
                      {
                        const T dp = c_dbasis[n * nq + p];
                        T       dq, dr;
                        if constexpr (preload_dbasis)
                          {
                            dq = r_q[n];
                            dr = r_r[n];
                          }
                        else
                          {
                            dq = s_D(n, q);
                            dr = s_D(n, r);
                          }
                        const Pkt uq = s_u(p, e, n, r);
                        const Pkt ur = s_u(p, e, q, n);

                        du[0][0] += dp * r_p0[n];
                        du[1][0] += dq * uq.v[0];
                        du[2][0] += dr * ur.v[0];
                        du[0][1] += dp * r_p1[n];
                        du[1][1] += dq * uq.v[1];
                        du[2][1] += dr * ur.v[1];
                        du[0][2] += dp * r_p2[n];
                        du[1][2] += dq * uq.v[2];
                        du[2][2] += dr * ur.v[2];
                      }

                    T f[3][3];
                    fluxes(du, J, wdetJ, f);

                    r_fr0[p] = f[0][0];
                    r_fr1[p] = f[1][0];
                    r_fr2[p] = f[2][0];
                    Pkt fs{};
                    fs.v[0]         = f[0][1];
                    fs.v[1]         = f[1][1];
                    fs.v[2]         = f[2][1];
                    s_w(p, e, q, r) = fs;
                    r_ft0[p]        = f[0][2];
                    r_ft1[p]        = f[1][2];
                    r_ft2[p]        = f[2][2];
                  }
              }
            store(s_kept, tid, 0, r_fr0);
            store(s_kept, tid, 1, r_fr1);
            store(s_kept, tid, 2, r_fr2);
            store(s_kept, tid, 3, r_ft0);
            store(s_kept, tid, 4, r_ft1);
            store(s_kept, tid, 5, r_ft2);
          }
        team.team_barrier();

        // the fluxes t to s_u, no longer needed
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e  = tid / nq2;
            const unsigned int qr = tid % nq2;
            load(s_kept, tid, 3, r_ft0);
            load(s_kept, tid, 4, r_ft1);
            load(s_kept, tid, 5, r_ft2);
            if (e < n_e)
              {
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    Pkt ft{};
                    ft.v[0]                     = r_ft0[p];
                    ft.v[1]                     = r_ft1[p];
                    ft.v[2]                     = r_ft2[p];
                    s_u(p, e, qr / nq, qr % nq) = ft;
                  }
              }
          }
        team.team_barrier();

        // stage 3: D^T of the fluxes r (registers), s (s_w), t (s_u) into r_ft
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e  = tid / nq2;
            const unsigned int qr = tid % nq2;
            const unsigned int q  = qr / nq;
            const unsigned int r  = qr % nq;
            load(s_kept, tid, 0, r_fr0);
            load(s_kept, tid, 1, r_fr1);
            load(s_kept, tid, 2, r_fr2);
            if (e < n_e)
              {
                T r_q[nq], r_r[nq];
                if constexpr (preload_dbasis)
                  {
#pragma unroll
                    for (unsigned int n = 0u; n < nq; ++n)
                      {
                        r_q[n] = s_D(q, n);
                        r_r[n] = s_D(r, n);
                      }
                  }
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    T acc0 = T(0), acc1 = T(0), acc2 = T(0);
#pragma unroll
                    for (unsigned int n = 0u; n < nq; ++n)
                      {
                        const T dp = c_dbasis[p * nq + n];
                        T       dq, dr;
                        if constexpr (preload_dbasis)
                          {
                            dq = r_q[n];
                            dr = r_r[n];
                          }
                        else
                          {
                            dq = s_D(q, n);
                            dr = s_D(r, n);
                          }
                        const Pkt fs = s_w(p, e, n, r);
                        const Pkt ft = s_u(p, e, q, n);

                        acc0 += r_fr0[n] * dp + fs.v[0] * dq + ft.v[0] * dr;
                        acc1 += r_fr1[n] * dp + fs.v[1] * dq + ft.v[1] * dr;
                        acc2 += r_fr2[n] * dp + fs.v[2] * dq + ft.v[2] * dr;
                      }
                    r_ft0[p] = acc0;
                    r_ft1[p] = acc1;
                    r_ft2[p] = acc2;
                  }
              }
            store(s_kept, tid, 3, r_ft0);
            store(s_kept, tid, 4, r_ft1);
            store(s_kept, tid, 5, r_ft2);
          }
        team.team_barrier();

        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e  = tid / nq2;
            const unsigned int qr = tid % nq2;
            load(s_kept, tid, 3, r_ft0);
            load(s_kept, tid, 4, r_ft1);
            load(s_kept, tid, 5, r_ft2);
            if (e < n_e)
              {
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    Pkt y{};
                    y.v[0]                      = r_ft0[p];
                    y.v[1]                      = r_ft1[p];
                    y.v[2]                      = r_ft2[p];
                    s_u(p, e, qr / nq, qr % nq) = y;
                  }
              }
          }
        team.team_barrier();

        // B^T direction 2: s_u -> s_w
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int p = tid / (nelmtPerBatch * nq);
            const unsigned int e = tid % (nelmtPerBatch * nq) / nq;
            const unsigned int q = tid % nq;
            if (e < n_e)
              {
                Pkt r_r[nq];
#pragma unroll
                for (unsigned int r = 0u; r < nq; ++r)
                  r_r[r] = s_u(p, e, q, r);
#pragma unroll
                for (unsigned int k = 0u; k < nm; ++k)
                  {
                    Pkt out{};
#pragma unroll
                    for (unsigned int r = 0u; r < nq; ++r)
                      {
                        const T b = c_basis[k * nq + r];
                        out.v[0] += b * r_r[r].v[0];
                        out.v[1] += b * r_r[r].v[1];
                        out.v[2] += b * r_r[r].v[2];
                      }
                    s_w(p, e, q, k) = out;
                  }
              }
          }
        team.team_barrier();

        // B^T direction 1: s_w -> s_u
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int p = tid / (nelmtPerBatch * nm);
            const unsigned int e = tid % (nelmtPerBatch * nm) / nm;
            const unsigned int k = tid % nm;
            if (p < nq && e < n_e)
              {
                Pkt r_q[nq];
#pragma unroll
                for (unsigned int q = 0u; q < nq; ++q)
                  r_q[q] = s_w(p, e, q, k);
#pragma unroll
                for (unsigned int j = 0u; j < nm; ++j)
                  {
                    Pkt out{};
#pragma unroll
                    for (unsigned int q = 0u; q < nq; ++q)
                      {
                        const T b = c_basis[j * nq + q];
                        out.v[0] += b * r_q[q].v[0];
                        out.v[1] += b * r_q[q].v[1];
                        out.v[2] += b * r_q[q].v[2];
                      }
                    s_u(p, e, j, k) = out;
                  }
              }
          }
        team.team_barrier();

        // B^T direction 0 and scatter
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e = tid / nm2;
            const unsigned int j = tid % nm2 / nm;
            const unsigned int k = tid % nm;
            if (e < n_e)
              {
                Pkt r_p[nq];
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  r_p[p] = s_u(p, e, j, k);
#pragma unroll
                for (unsigned int i = 0u; i < nm; ++i)
                  {
                    T acc0 = T(0), acc1 = T(0), acc2 = T(0);
#pragma unroll
                    for (unsigned int p = 0u; p < nq; ++p)
                      {
                        const T b = c_basis[i * nq + p];
                        acc0 += b * r_p[p].v[0];
                        acc1 += b * r_p[p].v[1];
                        acc2 += b * r_p[p].v[2];
                      }
                    access.write(0, first + e, i, j, k, acc0);
                    access.write(1, first + e, i, j, k, acc1);
                    access.write(2, first + e, i, j, k, acc2);
                  }
              }
          }
      }

      KOKKOS_INLINE_FUNCTION void
      compact_batch(const Member        &team,
                    const std::size_t    eb,
                    const ScratchDbasis &s_D,
                    const ScratchVec    &s_u,
                    const ScratchScalar &s_rqs,
                    const ScratchScalar &s_rqt,
                    const ScratchKept   &s_kept) const
      {
        const unsigned int rank  = team.team_rank();
        const unsigned int step  = team.team_size();
        const std::size_t  first = eb * nelmtPerBatch;
        const unsigned int n_e   = (nelmtPerBatch < nelmt - first) ?
                                     nelmtPerBatch :
                                     static_cast<unsigned int>(nelmt - first);

        // stage 1, one component after the other: s_u(c, p, e, q, r)
        for (unsigned int c = 0u; c < ncomp; ++c)
          {
            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int e = tid / nm2;
                const unsigned int j = tid % nm2 / nm;
                const unsigned int k = tid % nm;
                if (e < n_e)
                  {
                    T r_p[nm];
#pragma unroll
                    for (unsigned int i = 0u; i < nm; ++i)
                      r_p[i] = access.read(c, first + e, i, j, k);
#pragma unroll
                    for (unsigned int p = 0u; p < nq; ++p)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int i = 0u; i < nm; ++i)
                          acc += c_basis[i * nq + p] * r_p[i];
                        s_u(c, p, e, j, k) = acc;
                      }
                  }
              }
            team.team_barrier();

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int p = tid / (nelmtPerBatch * nm);
                const unsigned int e = tid % (nelmtPerBatch * nm) / nm;
                const unsigned int k = tid % nm;
                if (p < nq && e < n_e)
                  {
                    T r_q[nm];
#pragma unroll
                    for (unsigned int j = 0u; j < nm; ++j)
                      r_q[j] = s_u(c, p, e, j, k);
#pragma unroll
                    for (unsigned int q = 0u; q < nq; ++q)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int j = 0u; j < nm; ++j)
                          acc += c_basis[j * nq + q] * r_q[j];
                        s_rqs(p, e, q, k) = acc;
                      }
                  }
              }
            team.team_barrier();

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int p = tid / (nelmtPerBatch * nq);
                const unsigned int e = tid % (nelmtPerBatch * nq) / nq;
                const unsigned int q = tid % nq;
                if (e < n_e)
                  {
                    T r_r[nm];
#pragma unroll
                    for (unsigned int k = 0u; k < nm; ++k)
                      r_r[k] = s_rqs(p, e, q, k);
#pragma unroll
                    for (unsigned int r = 0u; r < nq; ++r)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int k = 0u; k < nm; ++k)
                          acc += c_basis[k * nq + r] * r_r[k];
                        s_u(c, p, e, q, r) = acc;
                      }
                  }
              }
            team.team_barrier();
          }

        // stage 2: fluxes r of all components and s, t of components 1, 2 in
        // registers, s, t of component 0 to s_rqs, s_rqt
        T r_fr0[nq], r_fr1[nq], r_fr2[nq];
        T r_f1s[nq], r_f1t[nq], r_f2s[nq], r_f2t[nq];
        for (unsigned int tid = rank; tid < teamSize; tid += step)
          {
            const unsigned int e  = tid / nq2;
            const unsigned int qr = tid % nq2;
            const unsigned int q  = qr / nq;
            const unsigned int r  = qr % nq;
            if (e < n_e)
              {
                T r_p0[nq], r_p1[nq], r_p2[nq];
                T r_q[nq], r_r[nq];
#pragma unroll
                for (unsigned int n = 0u; n < nq; ++n)
                  {
                    r_p0[n] = s_u(0u, n, e, q, r);
                    r_p1[n] = s_u(1u, n, e, q, r);
                    r_p2[n] = s_u(2u, n, e, q, r);
                    r_q[n]  = s_D(n, q);
                    r_r[n]  = s_D(n, r);
                  }

                const std::size_t g_elem_base = (first + e) * 10u * nq3 + qr;
#pragma unroll
                for (unsigned int p = 0u; p < nq; ++p)
                  {
                    T wdetJ, J[3][3];
                    geometry(g_elem_base + p * nq2, wdetJ, J);

                    T du[3][3] = {};
#pragma unroll
                    for (unsigned int n = 0u; n < nq; ++n)
                      {
                        const T dp = c_dbasis[n * nq + p];
                        const T dq = r_q[n];
                        const T dr = r_r[n];
                        du[0][0] += dp * r_p0[n];
                        du[1][0] += dq * s_u(0u, p, e, n, r);
                        du[2][0] += dr * s_u(0u, p, e, q, n);
                        du[0][1] += dp * r_p1[n];
                        du[1][1] += dq * s_u(1u, p, e, n, r);
                        du[2][1] += dr * s_u(1u, p, e, q, n);
                        du[0][2] += dp * r_p2[n];
                        du[1][2] += dq * s_u(2u, p, e, n, r);
                        du[2][2] += dr * s_u(2u, p, e, q, n);
                      }

                    T f[3][3];
                    fluxes(du, J, wdetJ, f);

                    r_fr0[p]          = f[0][0];
                    s_rqs(p, e, q, r) = f[0][1];
                    s_rqt(p, e, q, r) = f[0][2];
                    r_fr1[p]          = f[1][0];
                    r_f1s[p]          = f[1][1];
                    r_f1t[p]          = f[1][2];
                    r_fr2[p]          = f[2][0];
                    r_f2s[p]          = f[2][1];
                    r_f2t[p]          = f[2][2];
                  }
              }
            store(s_kept, tid, 0, r_fr0);
            store(s_kept, tid, 1, r_fr1);
            store(s_kept, tid, 2, r_fr2);
            store(s_kept, tid, 3, r_f1s);
            store(s_kept, tid, 4, r_f1t);
            store(s_kept, tid, 5, r_f2s);
            store(s_kept, tid, 6, r_f2t);
          }
        team.team_barrier();

        // stage 3, one component after the other
        for (unsigned int c = 0u; c < ncomp; ++c)
          {
            if (c > 0u)
              {
                for (unsigned int tid = rank; tid < teamSize; tid += step)
                  {
                    const unsigned int e  = tid / nq2;
                    const unsigned int qr = tid % nq2;
                    load(s_kept, tid, 3, r_f1s);
                    load(s_kept, tid, 4, r_f1t);
                    load(s_kept, tid, 5, r_f2s);
                    load(s_kept, tid, 6, r_f2t);
                    if (e < n_e)
                      {
#pragma unroll
                        for (unsigned int p = 0u; p < nq; ++p)
                          {
                            s_rqs(p, e, qr / nq, qr % nq) = (c == 1u) ? r_f1s[p] : r_f2s[p];
                            s_rqt(p, e, qr / nq, qr % nq) = (c == 1u) ? r_f1t[p] : r_f2t[p];
                          }
                      }
                  }
                team.team_barrier();
              }

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int e  = tid / nq2;
                const unsigned int qr = tid % nq2;
                const unsigned int q  = qr / nq;
                const unsigned int r  = qr % nq;
                load(s_kept, tid, 0, r_fr0);
                load(s_kept, tid, 1, r_fr1);
                load(s_kept, tid, 2, r_fr2);
                if (e < n_e)
                  {
                    T r_q[nq], r_r[nq];
#pragma unroll
                    for (unsigned int n = 0u; n < nq; ++n)
                      {
                        r_q[n] = s_D(q, n);
                        r_r[n] = s_D(r, n);
                      }
#pragma unroll
                    for (unsigned int p = 0u; p < nq; ++p)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int n = 0u; n < nq; ++n)
                          {
                            const T rfn = (c == 0u) ? r_fr0[n] : ((c == 1u) ? r_fr1[n] : r_fr2[n]);
                            acc += rfn * c_dbasis[p * nq + n] + s_rqs(p, e, n, r) * r_q[n] +
                                   s_rqt(p, e, q, n) * r_r[n];
                          }
                        s_u(0u, p, e, q, r) = acc;
                      }
                  }
              }
            team.team_barrier();

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int p = tid / (nelmtPerBatch * nq);
                const unsigned int e = tid % (nelmtPerBatch * nq) / nq;
                const unsigned int q = tid % nq;
                if (e < n_e)
                  {
                    T r_r[nq];
#pragma unroll
                    for (unsigned int r = 0u; r < nq; ++r)
                      r_r[r] = s_u(0u, p, e, q, r);
#pragma unroll
                    for (unsigned int k = 0u; k < nm; ++k)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int r = 0u; r < nq; ++r)
                          acc += c_basis[k * nq + r] * r_r[r];
                        s_rqs(p, e, q, k) = acc;
                      }
                  }
              }
            team.team_barrier();

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int p = tid / (nelmtPerBatch * nm);
                const unsigned int e = tid % (nelmtPerBatch * nm) / nm;
                const unsigned int k = tid % nm;
                if (p < nq && e < n_e)
                  {
                    T r_q[nq];
#pragma unroll
                    for (unsigned int q = 0u; q < nq; ++q)
                      r_q[q] = s_rqs(p, e, q, k);
#pragma unroll
                    for (unsigned int j = 0u; j < nm; ++j)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int q = 0u; q < nq; ++q)
                          acc += c_basis[j * nq + q] * r_q[q];
                        s_u(0u, p, e, j, k) = acc;
                      }
                  }
              }
            team.team_barrier();

            for (unsigned int tid = rank; tid < teamSize; tid += step)
              {
                const unsigned int e = tid / nm2;
                const unsigned int j = tid % nm2 / nm;
                const unsigned int k = tid % nm;
                if (e < n_e)
                  {
                    T r_p[nq];
#pragma unroll
                    for (unsigned int p = 0u; p < nq; ++p)
                      r_p[p] = s_u(0u, p, e, j, k);
#pragma unroll
                    for (unsigned int i = 0u; i < nm; ++i)
                      {
                        T acc = T(0);
#pragma unroll
                        for (unsigned int p = 0u; p < nq; ++p)
                          acc += c_basis[i * nq + p] * r_p[p];
                        access.write(c, first + e, i, j, k, acc);
                      }
                  }
              }
            if (c + 1u < ncomp)
              team.team_barrier();
          }
      }
    };

    // numBlocks teams, each one going through every numBlocks-th batch. Not
    // fenced.
    template <typename Access>
    void
    apply(const View &d_G, const Access &access, const unsigned int numBlocks) const
    {
      const std::size_t dataBytes  = fast_path ?
                                       2u * ScratchPkt::shmem_size() :
                                       ScratchVec::shmem_size() + 2u * ScratchScalar::shmem_size();
      const std::size_t keptBytes  = one_thread_per_team ?
                                       ScratchKept::shmem_size(teamSize * n_kept) :
                                       ScratchKept::shmem_size(1u);
      const std::size_t shmemBytes = ScratchDbasis::shmem_size() + dataBytes + keptBytes + 64u;

      Policy policy(numBlocks, team_size());
      policy.set_scratch_size(0, Kokkos::PerTeam(shmemBytes));

      Kokkos::parallel_for(
        "Benchmark::PortableLinearElasticityKernel",
        policy,
        Functor<Access>{nelmt, nbatches, c_basis, c_dbasis, d_dbasis, d_G, access, stress});
    }

  private:
    std::size_t               nelmt;
    std::size_t               nbatches;
    Kokkos::Array<T, nm * nq> c_basis;
    Kokkos::Array<T, nq * nq> c_dbasis;
    View                      d_dbasis;
    Stress                    stress;
  };
} // namespace Benchmark

#endif
