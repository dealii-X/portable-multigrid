// Elasticity residual on tetrahedra with one thread per element, the
// counterpart of Benchmark::LinearElasticityTetKernel
// (kernels/elasticity_benchmark_kernel_tet.h) with the same interface, data
// layouts, Access and Stress: a thread loads the 3 nm values of its element,
// goes through the quadrature points (gradient, material law, integration)
// and stores the result, all in registers; no barrier apart from the one
// after the load of the derivatives of the shape functions into shared
// memory. A team of blockSize threads goes through batches of blockSize
// elements. On a host backend a team has one thread. With linearized =
// true (the derivative of the stress at a state, see the benchmark kernel)
// the values of the state are in shared memory, [value][thread];
// tet_element_block_size() is the team size for which they fit. The index
// of a quadrature point passed to Stress is point_index(element, q,
// n_elements) = q * n_elements + element, consecutive for the threads of a
// team at one q.

#ifndef kernels_elasticity_tet_element_kernel_h
#define kernels_elasticity_tet_element_kernel_h

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "kernels/elasticity_benchmark_kernel_tet.h"

namespace Benchmark
{
  // blockSize of ElasticityTetElementKernel: 128, less if the state of the
  // linearized kernel does not fit into 32 kB of shared memory
  template <typename T>
  constexpr unsigned int
  tet_element_block_size(const unsigned int nm, const bool linearized)
  {
    unsigned int n = 128u;
    while (linearized && 3u * nm * n * sizeof(T) > 32768u && n > 16u)
      n /= 2u;
    return n;
  }



  template <typename T,
            const unsigned int nm,
            const unsigned int nq,
            typename Stress               = LinearElasticStress<T>,
            const unsigned int blockSize  = 128u,
            const bool         affine     = false,
            const bool         linearized = false>
  class ElasticityTetElementKernel
  {
  public:
    using View = Kokkos::View<T *>;

    static constexpr unsigned int ncomp = 3;

    // teams of one thread on a host backend
    static constexpr bool one_thread_per_team =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

    static constexpr unsigned int nelmtPerBatch = blockSize;
    static constexpr unsigned int nDb           = 3u * nq * nm;
    // linearized: the state, [3 nm][blockSize]
    static constexpr unsigned int nState = linearized ? 3u * nm * blockSize : 0u;
    // the derivatives of the shape functions in shared memory up to 40 kB
    // in all
    static constexpr bool useShmemDb = (nDb + nState) * sizeof(T) <= 40960u;

    ElasticityTetElementKernel(const std::size_t     nelmt,
                               const std::vector<T> &dbasis0,
                               const std::vector<T> &dbasis1,
                               const std::vector<T> &dbasis2,
                               const Stress         &stress,
                               const std::vector<T> &weights = {})
      : nelmt(nelmt)
      , nbatches((nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
      , d_db(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_db"), nDb)
      , d_weights(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_weights"), affine ? nq : 0u)
      , stress(stress)
    {
      if (dbasis0.size() != nm * nq || dbasis1.size() != nm * nq || dbasis2.size() != nm * nq)
        throw std::invalid_argument("ElasticityTetElementKernel: wrong size of the shape data");

      // [d][q][i]
      const std::vector<T> *src[3] = {&dbasis0, &dbasis1, &dbasis2};
      const auto            host   = Kokkos::create_mirror_view(d_db);
      for (unsigned int d = 0u; d < 3u; ++d)
        for (unsigned int q = 0u; q < nq; ++q)
          for (unsigned int i = 0u; i < nm; ++i)
            host((d * nq + q) * nm + i) = (*src[d])[i * nq + q];
      Kokkos::deep_copy(d_db, host);

      if (affine)
        {
          if (weights.size() != nq)
            throw std::invalid_argument("ElasticityTetElementKernel: nq quadrature weights needed");
          const auto host_weights = Kokkos::create_mirror_view(d_weights);
          for (unsigned int q = 0u; q < nq; ++q)
            host_weights(q) = weights[q];
          Kokkos::deep_copy(d_weights, host_weights);
        }
    }

    void
    set_stress(const Stress &new_stress)
    {
      stress = new_stress;
    }

    std::size_t
    n_batches() const
    {
      return nbatches;
    }

    // one team per batch up to 512 batches, then a team for 16 batches
    unsigned int
    default_n_teams() const
    {
      constexpr std::size_t minBlocks = 512u;
      if (nbatches <= minBlocks)
        return nbatches;
      const std::size_t amortized = (nbatches + 15u) / 16u;
      return (amortized > minBlocks) ? amortized : minBlocks;
    }

    // geometry values per element
    static constexpr unsigned int
    geometry_size()
    {
      return affine ? 10u : 10u * nq;
    }

    static constexpr unsigned int
    team_size()
    {
      return one_thread_per_team ? 1u : blockSize;
    }

    // the index passed to Stress
    KOKKOS_INLINE_FUNCTION static constexpr std::size_t
    point_index(const std::size_t element, const unsigned int q, const std::size_t n_elements)
    {
      return q * n_elements + element;
    }

    // out = A in on the element-local arrays of TetElementAccess
    void
    apply(const View &d_G, const View &d_in, const View &d_out, const unsigned int numBlocks) const
    {
      apply(d_G, TetElementAccess<T, nm>{d_in, d_out, nelmt}, numBlocks);
    }

    // linearized: out = A'(state) in
    void
    apply(const View        &d_G,
          const View        &d_in,
          const View        &d_out,
          const View        &d_state,
          const unsigned int numBlocks) const
    {
      apply(d_G, TetElementAccess<T, nm>{d_in, d_out, nelmt, d_state}, numBlocks);
    }

    // numBlocks teams, each one going through every numBlocks-th batch. Not
    // fenced.
    template <typename Access>
    void
    apply(const View &d_G, const Access &access, const unsigned int numBlocks) const
    {
      const std::size_t nelmt    = this->nelmt;
      const std::size_t nbatches = this->nbatches;
      const Stress      stress   = this->stress;

      const Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_db_ro(d_db);
      const Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_G_ro(d_G);
      const Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_weights_ro(
        d_weights);

      const unsigned int shmem_size = ((useShmemDb ? nDb : 1u) + nState) * sizeof(T);

      typedef Kokkos::TeamPolicy<>::member_type member_type;
      Kokkos::TeamPolicy<>                      policy(numBlocks, team_size());
      // level 0: shared memory on the GPU. The host backends limit it to
      // 32 KB, there level 1 beyond that
      const bool on_host =
        std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
      const int scratch_level =
        on_host && static_cast<int>(shmem_size) > Kokkos::TeamPolicy<>::scratch_size_max(0) ? 1 : 0;
      policy.set_scratch_size(scratch_level, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "Benchmark::ElasticityTetElementKernel", policy, KOKKOS_LAMBDA(member_type team) {
          T *s_db    = (T *)tet_team_scratch(team, scratch_level).get_shmem(shmem_size);
          T *s_state = s_db + (useShmemDb ? nDb : 1u);

          const unsigned int threadIdx  = team.team_rank();
          const unsigned int teamSize   = team.team_size();
          const unsigned int leagueSize = team.league_size();

          if (useShmemDb)
            {
              for (unsigned int idx = threadIdx; idx < nDb; idx += teamSize)
                s_db[idx] = d_db_ro(idx);
              team.team_barrier();
            }

          for (std::size_t eb = team.league_rank(); eb < nbatches; eb += leagueSize)
            for (unsigned int tid = threadIdx; tid < blockSize; tid += teamSize)
              {
                const std::size_t element = eb * blockSize + tid;
                if (element < nelmt)
                  {
                    T u[3][nm];
                    T r[3][nm];
#pragma unroll
                    for (unsigned int c = 0u; c < 3u; ++c)
                      {
#pragma unroll
                        for (unsigned int i = 0u; i < nm; ++i)
                          {
                            u[c][i] = access.read(c, element, i);
                            r[c][i] = T(0);
                            if (linearized)
                              {
                                s_state[(c * nm + i) * blockSize + tid] =
                                  TetLinearization<linearized>::template read_state<T>(access,
                                                                                       c,
                                                                                       element,
                                                                                       i);
                              }
                          }
                      }

                    // entries of an element nq apart, affine: 1
                    const unsigned int g_stride  = affine ? 1u : nq;
                    const std::size_t  g_element = element * (affine ? 10u : 10u * nq);

#pragma unroll 1
                    for (unsigned int q = 0u; q < nq; ++q)
                      {
                        const std::size_t g_base = affine ? g_element : g_element + q;
                        T                 wdetJ  = d_G_ro(g_base);
                        if (affine)
                          {
                            wdetJ *= d_weights_ro(q);
                          }
                        T J[3][3];
#pragma unroll
                        for (unsigned int d = 0u; d < 3u; ++d)
                          {
#pragma unroll
                            for (unsigned int a = 0u; a < 3u; ++a)
                              J[d][a] = d_G_ro(g_base + (1u + 3u * d + a) * g_stride);
                          }

                        // du[d][c] = d u_c / d xi_d, of the state as well
                        T du[3][3]       = {};
                        T du_state[3][3] = {};
#pragma unroll
                        for (unsigned int d = 0u; d < 3u; ++d)
                          {
#pragma unroll
                            for (unsigned int i = 0u; i < nm; ++i)
                              {
                                T b;
                                if (useShmemDb)
                                  {
                                    b = s_db[(d * nq + q) * nm + i];
                                  }
                                else
                                  {
                                    b = d_db_ro((d * nq + q) * nm + i);
                                  }
                                du[d][0] += b * u[0][i];
                                du[d][1] += b * u[1][i];
                                du[d][2] += b * u[2][i];
                                if (linearized)
                                  {
                                    du_state[d][0] += b * s_state[(0u * nm + i) * blockSize + tid];
                                    du_state[d][1] += b * s_state[(1u * nm + i) * blockSize + tid];
                                    du_state[d][2] += b * s_state[(2u * nm + i) * blockSize + tid];
                                  }
                              }
                          }

                        T grad[3][3];
                        T grad_state[3][3];
#pragma unroll
                        for (unsigned int c = 0u; c < 3u; ++c)
                          {
#pragma unroll
                            for (unsigned int a = 0u; a < 3u; ++a)
                              {
                                grad[c][a] =
                                  du[0][c] * J[0][a] + du[1][c] * J[1][a] + du[2][c] * J[2][a];
                                grad_state[c][a] = du_state[0][c] * J[0][a] +
                                                   du_state[1][c] * J[1][a] +
                                                   du_state[2][c] * J[2][a];
                              }
                          }

                        T P[3][3];
                        TetLinearization<linearized>::stress(
                          stress, point_index(element, q, nelmt), grad_state, grad, P);

                        // f[c][d] = w det J sum_a P[c][a] d xi_d / d x_a
                        T f[3][3];
#pragma unroll
                        for (unsigned int c = 0u; c < 3u; ++c)
                          {
#pragma unroll
                            for (unsigned int d = 0u; d < 3u; ++d)
                              f[c][d] =
                                wdetJ * (P[c][0] * J[d][0] + P[c][1] * J[d][1] + P[c][2] * J[d][2]);
                          }

#pragma unroll
                        for (unsigned int d = 0u; d < 3u; ++d)
                          {
#pragma unroll
                            for (unsigned int i = 0u; i < nm; ++i)
                              {
                                T b;
                                if (useShmemDb)
                                  {
                                    b = s_db[(d * nq + q) * nm + i];
                                  }
                                else
                                  {
                                    b = d_db_ro((d * nq + q) * nm + i);
                                  }
                                r[0][i] += b * f[0][d];
                                r[1][i] += b * f[1][d];
                                r[2][i] += b * f[2][d];
                              }
                          }
                      }

#pragma unroll
                    for (unsigned int c = 0u; c < 3u; ++c)
                      {
#pragma unroll
                        for (unsigned int i = 0u; i < nm; ++i)
                          access.write(c, element, i, r[c][i]);
                      }
                  }
              }
        });
    }

  private:
    const std::size_t nelmt;
    const std::size_t nbatches;

    Kokkos::View<T *> d_db;
    Kokkos::View<T *> d_weights;

    Stress stress;
  };



  // The kernels for tetrahedra: the benchmark's batches, batches with a
  // thread per (element, quadrature point) for all threads, one thread per
  // element
  enum class TetLayout
  {
    benchmark,
    packed,
    element
  };

  template <TetLayout layout,
            typename T,
            unsigned int nm,
            unsigned int nq,
            typename Stress,
            bool affine,
            bool linearized = false>
  using TetKernel = std::conditional_t<
    layout == TetLayout::element,
    ElasticityTetElementKernel<T,
                               nm,
                               nq,
                               Stress,
                               tet_element_block_size<T>(nm, linearized),
                               affine,
                               linearized>,
    LinearElasticityTetKernel<
      T,
      nm,
      nq,
      Stress,
      256u,
      affine,
      layout == TetLayout::packed ? tet_packed_elements<T>(nm, nq, 256u, linearized ? 2u : 1u) : 0u,
      linearized>>;
} // namespace Benchmark

#endif
