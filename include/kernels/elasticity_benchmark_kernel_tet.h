// The Kokkos linear elasticity kernel for tetrahedra of the dealii-X
// benchmarks (elasticity_kernels/include/kokkos_kernels/
// tetrahedron_linear_elasticity.hpp, commit 40fc1db,
// LinearElasticity::Parallel::Kokkos_LinearElasticityOperator), as a baseline
// for tetrahedral operators of this repository. The device buffers, the
// timing loop and the norm of the result moved to the caller. Changes to the
// kernel body: the material law is the functor Stress of
// kernels/elasticity_benchmark_kernel.h, the load of the input and the store
// of the result go through an Access object, read(c, element, i) and
// write(c, element, i, value), the shared memory is one block indexed by
// hand, and the thread-indexed blocks are loops over
// tid = team_rank, team_rank + team_size, ..., which run once per thread on
// the device. On a host backend (DefaultExecutionSpace ==
// DefaultHostExecutionSpace) a team has one thread; the partial sums of the
// integration, kept in registers over a barrier on the device, then go
// directly to their own part of the shared memory.
//
// nm shape functions and nq quadrature points per element, no tensor
// product:
//   G        [element][entry][q], entry 0 = quadrature weight * det J,
//            entries 1 + 3 * d + e = d xi_d / d x_e; affine elements
//            (affine = true): [element][entry] with entry 0 = det J, and
//            the quadrature weights given to the constructor
//   dbasis_d [i][q] = d phi_i / d xi_d (x_q)
// A team of blockSize threads works on blockSize / max(nq, 3 nm) elements
// at once: one thread per (component, element, shape function) for the load
// and the store, per (element, quadrature point) for the stress, and per
// (slice of the quadrature points, element, packet of shape functions) for
// the integration. With elementsPerBatch > 0 a team works on that many
// elements instead, a thread on several of these items in turn, and the
// partial sums have their own shared memory; tet_packed_elements() is the
// number of elements for which the stress uses all threads.
// Stress: stress(grad, P) with grad[i][j] = d u_i / d x_j and P the (first
// Piola-Kirchhoff) stress tested with grad v, not necessarily symmetric.
// With linearized = true the kernel applies the derivative of the stress:
// Access has read_state(c, element, i) for the state u in addition to
// read() for the direction, the team keeps both in shared memory, and
// Stress is stress(grad_state, grad, P).
// A Stress callable as stress(point, grad, P) gets the index of the
// quadrature point, point_index(element, q, n_elements) = element * nq + q,
// for data per point: stored by the residual, read by the operator
// linearized at it (linearized = false).

#ifndef kernels_elasticity_benchmark_kernel_tet_h
#define kernels_elasticity_benchmark_kernel_tet_h

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "kernels/elasticity_benchmark_kernel.h"

namespace Benchmark
{
  // the team scratch of the tet kernels: on the GPU always team_shmem() (level
  // 0, a compile-time choice, else the pointer is generic: more registers);
  // the host backends limit level 0 to 32 KB, there `level`
  template <typename Member>
  KOKKOS_INLINE_FUNCTION const auto &
  tet_team_scratch(const Member &team, [[maybe_unused]] const int level)
  {
    if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>)
      {
        return team.team_scratch(level);
      }
    else
      {
        return team.team_shmem();
      }
  }

  // the element-local arrays of the benchmark, [component][element][i] with
  // component stride n_elements * nm
  template <typename T, unsigned int nm>
  struct TetElementAccess
  {
    Kokkos::View<const T *> in;
    Kokkos::View<T *>       out;
    std::size_t             n_elements;
    // linearized kernels: the state
    Kokkos::View<const T *> state = {};

    KOKKOS_INLINE_FUNCTION T
    read(const unsigned int c, const std::size_t element, const unsigned int i) const
    {
      return in[(c * n_elements + element) * nm + i];
    }

    KOKKOS_INLINE_FUNCTION void
    write(const unsigned int c,
          const std::size_t  element,
          const unsigned int i,
          const T            value) const
    {
      out[(c * n_elements + element) * nm + i] = value;
    }

    KOKKOS_INLINE_FUNCTION T
    read_state(const unsigned int c, const std::size_t element, const unsigned int i) const
    {
      return state[(c * n_elements + element) * nm + i];
    }
  };



  // the calls of the kernels that differ with linearized
  template <bool linearized>
  struct TetLinearization
  {
    template <typename Stress, typename T>
    KOKKOS_INLINE_FUNCTION static void
    stress(const Stress     &stress,
           const std::size_t point,
           const T (&grad_state)[3][3],
           const T (&grad)[3][3],
           T (&P)[3][3])
    {
      if constexpr (linearized)
        {
          stress(grad_state, grad, P);
        }
      else if constexpr (std::is_invocable_v<const Stress &,
                                             std::size_t,
                                             const T (&)[3][3],
                                             T (&)[3][3]>)
        {
          stress(point, grad, P);
        }
      else
        {
          stress(grad, P);
        }
    }

    template <typename T, typename Access>
    KOKKOS_INLINE_FUNCTION static T
    read_state(const Access      &access,
               const unsigned int c,
               const std::size_t  element,
               const unsigned int i)
    {
      if constexpr (linearized)
        {
          return access.read_state(c, element, i);
        }
      else
        {
          return T(0);
        }
    }
  };



  // 128 bits: 4 floats or 2 doubles
  template <typename T>
  struct alignas(16) TetPacket
  {
    static constexpr unsigned int width = 16u / sizeof(T);
    T                             v[width];
  };



  // elementsPerBatch of LinearElasticityTetKernel with a thread per
  // (element, quadrature point) for all threads of a team, as far as 32 kB of
  // shared memory allow; n_fields = 2 for the linearized kernel
  template <typename T>
  constexpr unsigned int
  tet_packed_elements(const unsigned int nm,
                      const unsigned int nq,
                      const unsigned int blockSize = 256u,
                      const unsigned int n_fields  = 1u)
  {
    const unsigned int W   = TetPacket<T>::width;
    const unsigned int nmW = (nm + W - 1u) / W;
    unsigned int       n   = (blockSize >= nq) ? blockSize / nq : 1u;
    for (; n > 1u; --n)
      {
        const unsigned int split   = (n * nmW < blockSize) ? blockSize / (n * nmW) : 1u;
        const unsigned int packets = 3u * nq * nmW + 3u * n_fields * n * nmW + (9u / W) * n * nq +
                                     (n * nq + W - 1u) / W + 3u * split * n * nmW;
        if (packets * sizeof(TetPacket<T>) <= 32768u)
          break;
      }
    // not fewer than without elementsPerBatch
    const unsigned int n_default = blockSize / ((nq > 3u * nm) ? nq : (3u * nm));
    return (n > n_default) ? n : n_default;
  }



  template <typename T,
            const unsigned int nm,
            const unsigned int nq,
            typename Stress                     = LinearElasticStress<T>,
            const unsigned int blockSize        = 256u,
            const bool         affine           = false,
            const unsigned int elementsPerBatch = 0u,
            const bool         linearized       = false>
  class LinearElasticityTetKernel
  {
  public:
    using View   = Kokkos::View<T *>;
    using Packet = TetPacket<T>;

    static constexpr unsigned int ncomp = 3;

    // teams of one thread on a host backend
    static constexpr bool one_thread_per_team =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

    static constexpr unsigned int W             = Packet::width;
    static constexpr unsigned int nmW           = (nm + W - 1u) / W;
    static constexpr unsigned int nDbPkts       = 3u * nq * nmW;
    static constexpr unsigned int nelmtPerBatch = elementsPerBatch > 0u ?
                                                    elementsPerBatch :
                                                    blockSize / ((nq > 3u * nm) ? nq : (3u * nm));
    // the partial sums of the integration in their own shared memory
    static constexpr bool         separateRed = one_thread_per_team || elementsPerBatch > 0u;
    static constexpr unsigned int inStride    = nelmtPerBatch * nm;
    static constexpr unsigned int inPktStride = nelmtPerBatch * nmW;
    static constexpr unsigned int fluxStride  = nelmtPerBatch * nq;
    static constexpr unsigned int nFluxPkts   = 9u / W;
    // slices of the quadrature points in the integration
    static constexpr unsigned int sqSplit =
      (inPktStride > 0u && inPktStride < blockSize) ? blockSize / inPktStride : 1u;

    static_assert(sizeof(T) == 4u || sizeof(T) == 8u, "float or double");
    static_assert(blockSize >= 64u && blockSize >= nq && blockSize >= 3u * nm,
                  "blockSize must be at least max(64, nq, 3 * nm).");
    static_assert(nelmtPerBatch >= 1u, "no element in a batch");

    // shared memory in packets: the remaining flux as T after the packets of
    // the fluxes; the partial sums overlay the fluxes on the device
    static constexpr unsigned int nFieldPkts = ncomp * inPktStride;
    static constexpr unsigned int nInPkts    = (linearized ? 2u : 1u) * nFieldPkts;
    static constexpr unsigned int nFluxPPkts = nFluxPkts * fluxStride;
    static constexpr unsigned int nFluxRPkts = (fluxStride + W - 1u) / W;
    static constexpr unsigned int nRedPkts   = ncomp * sqSplit * inPktStride;
    static constexpr unsigned int nStagePkts =
      (nFluxPPkts + nFluxRPkts > nRedPkts) ? (nFluxPPkts + nFluxRPkts) : nRedPkts;
    // the derivatives of the shape functions in shared memory if all of it
    // stays below 32 kB, as in the benchmark
    static constexpr bool useShmemDb = (nDbPkts + nInPkts + nStagePkts) * sizeof(Packet) <= 32768u;

    LinearElasticityTetKernel(const std::size_t     nelmt,
                              const std::vector<T> &dbasis0,
                              const std::vector<T> &dbasis1,
                              const std::vector<T> &dbasis2,
                              const Stress         &stress,
                              const std::vector<T> &weights = {})
      : nelmt(nelmt)
      , nbatches((nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
      , d_db(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_db"), nDbPkts)
      , d_weights(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_weights"), affine ? nq : 0u)
      , stress(stress)
    {
      if (dbasis0.size() != nm * nq || dbasis1.size() != nm * nq || dbasis2.size() != nm * nq)
        throw std::invalid_argument("LinearElasticityTetKernel: wrong size of the shape data");
      if (affine)
        {
          if (weights.size() != nq)
            throw std::invalid_argument("LinearElasticityTetKernel: nq quadrature weights needed");
          const auto host = Kokkos::create_mirror_view(d_weights);
          for (unsigned int q = 0u; q < nq; ++q)
            host(q) = weights[q];
          Kokkos::deep_copy(d_weights, host);
        }

      // [d][q][packet], zero-padded to nmW * W shape functions
      const std::vector<T> *src[3] = {&dbasis0, &dbasis1, &dbasis2};
      const auto            host   = Kokkos::create_mirror_view(d_db);
      for (unsigned int d = 0u; d < 3u; ++d)
        for (unsigned int q = 0u; q < nq; ++q)
          for (unsigned int k = 0u; k < nmW; ++k)
            {
              Packet pkt{};
              for (unsigned int j = 0u; j < W; ++j)
                {
                  const unsigned int i = k * W + j;
                  pkt.v[j]             = (i < nm) ? (*src[d])[i * nq + q] : T(0);
                }
              host((d * nq + q) * nmW + k) = pkt;
            }
      Kokkos::deep_copy(d_db, host);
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

    // the benchmark's number of teams: one per batch up to 512 batches, then
    // a team for 16 batches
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

    // number of threads per team the kernel requires
    static constexpr unsigned int
    team_size()
    {
      return one_thread_per_team ? 1u : blockSize;
    }

    // the index passed to Stress: consecutive for the threads of the stress,
    // one per (element, quadrature point)
    KOKKOS_INLINE_FUNCTION static constexpr std::size_t
    point_index(const std::size_t element, const unsigned int q, const std::size_t)
    {
      return element * nq + q;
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

      const Kokkos::View<const Packet *, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_db_ro(d_db);
      const Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>>      d_G_ro(d_G);
      const Kokkos::View<const T *, Kokkos::MemoryTraits<Kokkos::RandomAccess>>      d_weights_ro(
        d_weights);

      const unsigned int nShmemPkts =
        (useShmemDb ? nDbPkts : 0u) + nInPkts +
        (separateRed ? nFluxPPkts + nFluxRPkts + nRedPkts : nStagePkts);
      const unsigned int shmem_size = nShmemPkts * sizeof(Packet);

      typedef Kokkos::TeamPolicy<>::member_type member_type;
      Kokkos::TeamPolicy<>                      policy(numBlocks, team_size());
      // level 0: shared memory on the GPU. The host backends limit it to
      // 32 KB, there level 1 beyond that
      const bool on_host =
        std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
      const int scratch_level =
        on_host && static_cast<int>(shmem_size + alignof(Packet)) >
                     Kokkos::TeamPolicy<>::scratch_size_max(0) ?
          1 :
          0;
      policy.set_scratch_size(scratch_level, Kokkos::PerTeam(shmem_size + alignof(Packet)));

      Kokkos::parallel_for(
        "Benchmark::LinearElasticityTetKernel", policy, KOKKOS_LAMBDA(member_type team) {
          Packet *s_db = (Packet *)tet_team_scratch(team, scratch_level)
                           .get_shmem_aligned(shmem_size, alignof(Packet));
          Packet *s_in = s_db + (useShmemDb ? nDbPkts : 0u);
          Packet *s_state = s_in + nFieldPkts;
          Packet *s_fluxP = s_in + nInPkts;
          T      *s_fluxR = (T *)(s_fluxP + nFluxPPkts);
          Packet *s_red   = separateRed ? s_fluxP + nFluxPPkts + nFluxRPkts : s_fluxP;

          const unsigned int threadIdx  = team.team_rank();
          const unsigned int teamSize   = team.team_size();
          const unsigned int leagueSize = team.league_size();

          if (useShmemDb)
            {
              for (unsigned int idx = threadIdx; idx < nDbPkts; idx += teamSize)
                s_db[idx] = d_db_ro(idx);
            }
          // the padding of the last packet stays zero
          if (nm % W != 0u)
            {
              const Packet zero{};
              for (unsigned int idx = threadIdx; idx < nInPkts; idx += teamSize)
                s_in[idx] = zero;
            }
          team.team_barrier();

          for (std::size_t eb = team.league_rank(); eb < nbatches; eb += leagueSize)
            {
              const std::size_t  batchOffset = eb * nelmtPerBatch;
              const std::size_t  remaining   = nelmt - batchOffset;
              const unsigned int c_nelmt =
                (nelmtPerBatch < remaining) ? nelmtPerBatch : static_cast<unsigned int>(remaining);

              // Step 1: load, s_in[c][e][k].v[j]
              for (unsigned int tid = threadIdx; tid < ncomp * inStride; tid += teamSize)
                {
                  const unsigned int c   = tid / inStride;
                  const unsigned int rem = tid % inStride;
                  const unsigned int e   = rem / nm;
                  const unsigned int i   = rem % nm;
                  if (c < ncomp && e < c_nelmt)
                    {
                      s_in[(c * nelmtPerBatch + e) * nmW + i / W].v[i % W] =
                        access.read(c, batchOffset + e, i);
                      if (linearized)
                        {
                          s_state[(c * nelmtPerBatch + e) * nmW + i / W].v[i % W] =
                            TetLinearization<linearized>::template read_state<T>(access,
                                                                                 c,
                                                                                 batchOffset + e,
                                                                                 i);
                        }
                    }
                }
              team.team_barrier();

              // Step 2 & 3: derivatives, chain rule, material law, fluxes
              for (unsigned int tid = threadIdx; tid < fluxStride; tid += teamSize)
                {
                  const unsigned int e = tid / nq;
                  const unsigned int q = tid % nq;
                  if (e < c_nelmt)
                    {
                      // entries of an element nq apart, affine: 1
                      const unsigned int g_stride = affine ? 1u : nq;
                      const std::size_t  g_base =
                        affine ? (batchOffset + e) * 10u : (batchOffset + e) * 10u * nq + q;
                      T wdetJ = d_G_ro(g_base);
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
#pragma unroll 1
                      for (unsigned int k = 0u; k < nmW; ++k)
                        {
                          const Packet u0 = s_in[(0u * nelmtPerBatch + e) * nmW + k];
                          const Packet u1 = s_in[(1u * nelmtPerBatch + e) * nmW + k];
                          const Packet u2 = s_in[(2u * nelmtPerBatch + e) * nmW + k];

#pragma unroll
                          for (unsigned int d = 0u; d < 3u; ++d)
                            {
                              Packet b;
                              if (useShmemDb)
                                {
                                  b = s_db[(d * nq + q) * nmW + k];
                                }
                              else
                                {
                                  b = d_db_ro((d * nq + q) * nmW + k);
                                }
#pragma unroll
                              for (unsigned int j = 0u; j < W; ++j)
                                {
                                  du[d][0] += b.v[j] * u0.v[j];
                                  du[d][1] += b.v[j] * u1.v[j];
                                  du[d][2] += b.v[j] * u2.v[j];
                                }
                              if (linearized)
                                {
                                  const Packet s0 = s_state[(0u * nelmtPerBatch + e) * nmW + k];
                                  const Packet s1 = s_state[(1u * nelmtPerBatch + e) * nmW + k];
                                  const Packet s2 = s_state[(2u * nelmtPerBatch + e) * nmW + k];
#pragma unroll
                                  for (unsigned int j = 0u; j < W; ++j)
                                    {
                                      du_state[d][0] += b.v[j] * s0.v[j];
                                      du_state[d][1] += b.v[j] * s1.v[j];
                                      du_state[d][2] += b.v[j] * s2.v[j];
                                    }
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
                        stress, point_index(batchOffset + e, q, nelmt), grad_state, grad, P);

                      // f[3 c + d] = w det J sum_a P[c][a] d xi_d / d x_a
                      T f[9];
#pragma unroll
                      for (unsigned int c = 0u; c < 3u; ++c)
                        {
#pragma unroll
                          for (unsigned int d = 0u; d < 3u; ++d)
                            f[3u * c + d] =
                              wdetJ * (P[c][0] * J[d][0] + P[c][1] * J[d][1] + P[c][2] * J[d][2]);
                        }

#pragma unroll
                      for (unsigned int p = 0u; p < nFluxPkts; ++p)
                        {
                          Packet pkt;
#pragma unroll
                          for (unsigned int j = 0u; j < W; ++j)
                            pkt.v[j] = f[p * W + j];
                          s_fluxP[p * fluxStride + tid] = pkt;
                        }
                      s_fluxR[tid] = f[8];
                    }
                }
              team.team_barrier();

              // Step 4: integration, the quadrature points split in sqSplit
              // slices; partial sums acc
              Packet acc[3];
              for (unsigned int tid = threadIdx; tid < sqSplit * inPktStride; tid += teamSize)
                {
                  const unsigned int qs  = tid / inPktStride;
                  const unsigned int rem = tid % inPktStride;
                  const unsigned int e   = rem / nmW;
                  const unsigned int k   = rem % nmW;
#pragma unroll
                  for (unsigned int c = 0u; c < ncomp; ++c)
                    acc[c] = Packet{};

                  if (qs < sqSplit && e < c_nelmt)
                    {
#pragma unroll 1
                      for (unsigned int q = qs; q < nq; q += sqSplit)
                        {
                          const unsigned int fIdx = e * nq + q;
                          T                  f[9];
#pragma unroll
                          for (unsigned int p = 0u; p < nFluxPkts; ++p)
                            {
                              const Packet pkt = s_fluxP[p * fluxStride + fIdx];
#pragma unroll
                              for (unsigned int j = 0u; j < W; ++j)
                                f[p * W + j] = pkt.v[j];
                            }
                          f[8] = s_fluxR[fIdx];

#pragma unroll
                          for (unsigned int d = 0u; d < 3u; ++d)
                            {
                              Packet b;
                              if (useShmemDb)
                                {
                                  b = s_db[(d * nq + q) * nmW + k];
                                }
                              else
                                {
                                  b = d_db_ro((d * nq + q) * nmW + k);
                                }
#pragma unroll
                              for (unsigned int j = 0u; j < W; ++j)
                                {
                                  acc[0].v[j] += b.v[j] * f[0u + d];
                                  acc[1].v[j] += b.v[j] * f[3u + d];
                                  acc[2].v[j] += b.v[j] * f[6u + d];
                                }
                            }
                        }

                      if (separateRed)
                        {
                          for (unsigned int c = 0u; c < ncomp; ++c)
                            s_red[((c * sqSplit + qs) * nelmtPerBatch + e) * nmW + k] = acc[c];
                        }
                    }
                }
              team.team_barrier();

              // the partial sums overlay the fluxes
              if (!separateRed)
                {
                  const unsigned int qs  = threadIdx / inPktStride;
                  const unsigned int rem = threadIdx % inPktStride;
                  const unsigned int e   = rem / nmW;
                  const unsigned int k   = rem % nmW;
                  if (qs < sqSplit && e < c_nelmt)
                    {
#pragma unroll
                      for (unsigned int c = 0u; c < ncomp; ++c)
                        s_red[((c * sqSplit + qs) * nelmtPerBatch + e) * nmW + k] = acc[c];
                    }
                }
              team.team_barrier();

              // Step 5: sum of the slices, store
              for (unsigned int tid = threadIdx; tid < ncomp * inStride; tid += teamSize)
                {
                  const unsigned int c   = tid / inStride;
                  const unsigned int rem = tid % inStride;
                  const unsigned int e   = rem / nm;
                  const unsigned int i   = rem % nm;
                  if (c < ncomp && e < c_nelmt)
                    {
                      T val = T(0);
#pragma unroll
                      for (unsigned int s = 0u; s < sqSplit; ++s)
                        val +=
                          s_red[((c * sqSplit + s) * nelmtPerBatch + e) * nmW + i / W].v[i % W];
                      access.write(c, batchOffset + e, i, val);
                    }
                }
            }
        });
    }

  private:
    const std::size_t nelmt;
    const std::size_t nbatches;

    Kokkos::View<Packet *> d_db;
    Kokkos::View<T *>      d_weights;

    Stress stress;
  };
} // namespace Benchmark

#endif
