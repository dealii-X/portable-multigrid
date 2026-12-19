#ifndef laplace_dg_cell_centric_kernel_h
#define laplace_dg_cell_centric_kernel_h

// Cell-centric evaluation of the DG Laplace operator (SIPG) in a single
// kernel, in the style of the cell-based loop of ExaDG's LaplaceOperatorDG:
// each cell computes its cell integral and the integrals on all of its faces,
// reading the DoFs of its face neighbors directly from the source vector, and
// writes only its own entries of the destination vector. Faces between two
// cells are computed twice, once from each side; there are no global face
// arrays and no atomics. The arithmetic matches compute_cell(),
// compute_inner_faces(), compute_boundary_faces() and
// distribute_face_to_global() of laplace_dg_kokkos_kernels.h up to rounding.
//
// Neighbors on other MPI ranks: the values and normal derivatives of the
// neighbor on such a face (its trace) are read from a receive buffer, which
// the neighbor's rank filled with compute_face_traces().
//
// Restrictions of this prototype: dim == 3, nm <= nq, faces in standard
// orientation (as in the face kernels).

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include "laplace_dg_kokkos_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace BK3
{
  namespace DG
  {
    // Per-cell face table of compute_cell_centric(), entry (k, f, cell) for
    // face f of an owned cell:
    //   k = 0: (face index << 2) | (boundary face << 1) | side, with side 0
    //          if the cell is the minus (interior) cell of an inner face,
    //          side 1 if it is the plus cell; the face index refers to the
    //          inner or boundary face arrays
    //   k = 1: inner face: (neighbor cell << 3) | neighbor's face number;
    //          boundary face: boundary id
    //   k = 2: face to a cell of another MPI rank: block of the neighbor's
    //          trace in the receive buffer (values, then normal derivatives
    //          at the face quadrature points); numbers::invalid_unsigned_int
    //          otherwise
    using CellFaceView = Kokkos::View<unsigned int ***, MemorySpace::Default::kokkos_space>;

    // Scratch entries of one cell, see compute_cell_centric()
    // Element-wise block-Jacobi preconditioner by fast diagonalization: the
    // block of a cell is A_K = M_2 x M_1 x L_0 + M_2 x L_1 x M_0 + L_2 x M_1 x
    // M_0 with the 1D mass matrices M_d and the 1D interior-penalty matrices
    // L_d (stiffness plus the face terms of the cell's two faces in direction
    // d); with the generalized eigenvectors L_d S_d = M_d S_d Lambda_d,
    // S_d^T M_d S_d = I:
    //   A_K^{-1} = (S_2 x S_1 x S_0) (Lambda_0 + Lambda_1 + Lambda_2)^{-1}
    //              (S_2 x S_1 x S_0)^T.
    // The distinct 1D problems are stored once: eigenvectors(u * nm^2 + i *
    // nm + a) = S(i, a) (row i: shape function), eigenvalues(u * nm + a), and
    // the cell's problem in direction d is u = index(d, cell).
    template <typename Number>
    struct BlockJacobiData
    {
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>        eigenvectors;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>        eigenvalues;
      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> index;
    };

    // values(e) <- A_K^{-1} values(e) for the c_n cells cell_of(e) of the
    // team, values(e) holding nm^3 entries in lexicographic order (x
    // fastest). Contains team barriers: call with the whole team.
    template <int nm, typename Number, typename Member, typename ValuesOf, typename CellOf>
    KOKKOS_INLINE_FUNCTION void
    apply_fast_diagonalization(const Member                  &team_member,
                               const BlockJacobiData<Number> &data,
                               const int                      c_n,
                               const ValuesOf                &values,
                               const CellOf                  &cell_of)
    {
      constexpr int nm2 = nm * nm;
      constexpr int nm3 = nm2 * nm;

      const int threadIdx = team_member.team_rank();
      const int blockSize = team_member.team_size();

      // one sweep along direction d, with S^T (forward) or S (backward); each
      // thread transforms one line in place
      const auto sweep = [&](const int d, const bool forward)
      {
        for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
          {
            const int e      = tid / nm2;
            const int l      = tid % nm2;
            const int stride = d == 0 ? 1 : d == 1 ? nm : nm2;
            const int start  = d == 0 ? l * nm : d == 1 ? (l / nm) * nm2 + l % nm : l;

            const Number *S =
              data.eigenvectors.data() + std::size_t(data.index(d, cell_of(e))) * nm2;
            Number *v = values(e) + start;

            Number in[nm];
            for (int i = 0; i < nm; ++i)
              in[i] = v[i * stride];
            for (int a = 0; a < nm; ++a)
              {
                Number sum = 0;
                if (forward)
                  for (int i = 0; i < nm; ++i)
                    sum += S[i * nm + a] * in[i];
                else
                  for (int i = 0; i < nm; ++i)
                    sum += S[a * nm + i] * in[i];
                v[a * stride] = sum;
              }
          }
        team_member.team_barrier();
      };

      for (int d = 0; d < 3; ++d)
        sweep(d, true);

      for (int tid = threadIdx; tid < c_n * nm3; tid += blockSize)
        {
          const int    e    = tid / nm3;
          const int    idx  = tid % nm3;
          const int    cell = cell_of(e);
          const Number lambda =
            data.eigenvalues[std::size_t(data.index(0, cell)) * nm + idx % nm] +
            data.eigenvalues[std::size_t(data.index(1, cell)) * nm + (idx / nm) % nm] +
            data.eigenvalues[std::size_t(data.index(2, cell)) * nm + idx / nm2];
          values(e)[idx] /= lambda;
        }
      team_member.team_barrier();

      for (int d = 0; d < 3; ++d)
        sweep(d, false);
    }

    // Chebyshev update fused into the store of the cell-centric kernel: with
    // rhs != nullptr, the kernel computes for each DoF i of a cell, with
    // x = vector_in and (A x)_i from the cell and face integrals,
    //   vector_out[i] = factor2 * diagonal_inverse[i] * (rhs[i] - (A x)_i)
    //                   + (1 + factor1) * x[i] - factor1 * vector_out[i],
    // the last term only with use_old (vector_out holds x_old on entry and
    // receives x_new). All DoFs of a DG cell belong to that cell only, so (A
    // x)_i is complete at the end of the cell and no other team reads or
    // writes vector_out[i]. With rhs == nullptr: vector_out[i] = (A x)_i.
    // With use_block_jacobi, diagonal_inverse[i] * (rhs[i] - (A x)_i) is
    // replaced by the block-Jacobi preconditioner applied to the cell's
    // residual, see BlockJacobiData.
    template <typename Number>
    struct ChebyshevUpdate
    {
      const Number           *rhs              = nullptr;
      const Number           *diagonal_inverse = nullptr;
      Number                  factor1          = 0;
      Number                  factor2          = 0;
      bool                    use_old          = false;
      bool                    use_block_jacobi = false;
      BlockJacobiData<Number> block_jacobi;
    };

    // Residual and restriction fused into the store of the cell-centric
    // kernel (as ExaDG's vmult_residual_and_restrict_to_fe()): for each DoF i
    // of a cell, r_i = rhs[i] - (A x)_i is complete at the end of the cell
    // (all DoFs of a DG cell belong to that cell), and the restriction to the
    // continuous space of the same degree adds it to the coarse DoF at the
    // same position, coarse[coarse_dofs(i, cell)] += r_i (invalid index:
    // constrained coarse DoF, skipped). With atomic == false the caller
    // guarantees that the cells of one launch share no coarse DoF.
    template <typename Number>
    struct ResidualRestriction
    {
      const Number                                                     *rhs    = nullptr;
      Number                                                           *coarse = nullptr;
      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> coarse_dofs;
      bool                                                              atomic = true;
    };

    template <int nm, int nq>
    constexpr int
    cell_centric_scratch_per_cell()
    {
      constexpr int nq3 = nq * nq * nq;
      constexpr int nf  = nq * nq;
      // values, 3 gradient arrays, uS, ndS, uO, ndO and the face flux
      // terms fv, fn, ft0, ft1 (6 faces each)
      return nq3 + 3 * nq3 + 8 * 6 * nf;
    }

    template <int nm, int nq>
    constexpr int
    cell_centric_scratch_shared()
    {
      return nm * nq + nq * nq + 4 * nq + 4 * nm;
    }

    template <int  dim,
              int  nm,
              int  nq,
              typename Number,
              bool use_block_jacobi     = false,
              bool residual_restriction = false>
    void
    compute_cell_centric(
      const DeviceView<Number> shape_values,
      const DeviceView<Number> co_shape_gradients,
      const DeviceView<Number> geometric_transformation_cell,
      const DeviceView<Number> vector_in,
      DeviceView<Number>       vector_out,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                                                                          interpolate_quad_to_boundary,
      const DoFIndicesView                                                dof_indices,
      const CellFaceView                                                  cell_faces,
      const Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jxn_inner,
      const Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jxw_inner,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_inner,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    jxn_boundary,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    jxw_boundary,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_boundary,
      // traces of the neighbors on other MPI ranks, see cell_faces
      const DeviceView<Number> received_traces,
      // the cells cell_list(list_offset), ..., cell_list(list_offset +
      // n_cells - 1) are computed
      const Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> cell_list,
      const unsigned int                                                     list_offset,
      const unsigned int                                                     n_cells,
      const unsigned int                                                     n_cells_per_batch,
      const unsigned int threads_per_cell = nq * nq,
      // the DoFs of each cell are dof_indices(0, cell) + i, i < nm^3, without
      // constrained DoFs: one index load per cell instead of one per DoF
      const bool contiguous_dofs = false,
      // without the fence the kernel runs asynchronously
      const bool fence = true,
      // fused Chebyshev update instead of the plain store, see
      // ChebyshevUpdate
      const ChebyshevUpdate<Number> cheby = {},
      // residual and restriction instead of the store, see
      // ResidualRestriction; only with the template argument
      // residual_restriction
      const ResidualRestriction<Number> restriction = {})
    {
      if (n_cells == 0)
        return;
      Assert(use_block_jacobi == (cheby.rhs != nullptr && cheby.use_block_jacobi),
             ExcMessage("Template argument use_block_jacobi does not match cheby"));

      static_assert(dim == 3, "The cell-centric kernel is only implemented for dim == 3");
      static_assert(nm <= nq, "The cell-centric kernel needs nm <= nq");

      constexpr int nq3 = nq * nq * nq;
      constexpr int nm2 = nm * nm;
      constexpr int nf  = nq * nq; // quadrature points per face

      constexpr int per_cell = cell_centric_scratch_per_cell<nm, nq>();
      constexpr int shared   = cell_centric_scratch_shared<nm, nq>();

      const int nelmt         = n_cells;
      const int nelmtPerBatch = std::max(1, std::min<int>(n_cells_per_batch, nelmt));
      const int n_batches     = (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;

      const int threadsPerBlock = Kokkos::max<int>(1, threads_per_cell) * nelmtPerBatch;
      const int shmem_size      = (shared + per_cell * nelmtPerBatch) * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(n_batches, threadsPerBlock);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "BK3::DG::compute_cell_centric",
        policy,
        KOKKOS_LAMBDA(member_type team_member) {
          Number r_p[nq];
          Number r_q[nq];
          Number r_r[nq];

          constexpr int lookup_tangents_3d[3][2] = {{1, 2}, {0, 2}, {0, 1}};

          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values = scratch;
          Number *s_co_grad      = s_shape_values + nm * nq;
          // quadrature values -> value / derivative on side 0 / 1 of the
          // unit interval
          Number *s_qb_v0 = s_co_grad + nq * nq;
          Number *s_qb_v1 = s_qb_v0 + nq;
          Number *s_qb_d0 = s_qb_v1 + nq;
          Number *s_qb_d1 = s_qb_d0 + nq;
          // DoF values -> value / derivative on side 0 / 1
          Number *s_db_v0 = s_qb_d1 + nq;
          Number *s_db_v1 = s_db_v0 + nm;
          Number *s_db_d0 = s_db_v1 + nm;
          Number *s_db_d1 = s_db_d0 + nm;

          Number *cell_scratch = s_db_d1 + nm;

          // per-cell scratch: e * per_cell +
          //   [0, nq3)             values
          //   [nq3, 4 nq3)         three gradient arrays, reused for the
          //                        face work (G)
          //   then 4 arrays of 6 faces x nf: uS, ndS, uO, ndO
          const auto values = [&](const int e) { return cell_scratch + e * per_cell; };
          const auto grads  = [&](const int e) { return cell_scratch + e * per_cell + nq3; };
          const auto uS  = [&](const int e) { return cell_scratch + e * per_cell + 4 * nq3; };
          const auto ndS = [&](const int e) { return uS(e) + 6 * nf; };
          const auto uO  = [&](const int e) { return uS(e) + 12 * nf; };
          const auto ndO = [&](const int e) { return uS(e) + 18 * nf; };

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
            s_shape_values[tid] = shape_values[tid];
          for (int tid = threadIdx; tid < nq * nq; tid += blockSize)
            s_co_grad[tid] = co_shape_gradients[tid];
          for (int tid = threadIdx; tid < nq; tid += blockSize)
            {
              s_qb_v0[tid] = interpolate_quad_to_boundary(0, tid, 0);
              s_qb_v1[tid] = interpolate_quad_to_boundary(0, tid, 1);
              s_qb_d0[tid] = interpolate_quad_to_boundary(1, tid, 0);
              s_qb_d1[tid] = interpolate_quad_to_boundary(1, tid, 1);
            }
          for (int tid = threadIdx; tid < nm; tid += blockSize)
            {
              Number v0 = 0, v1 = 0, d0 = 0, d1 = 0;
              for (int n = 0; n < nq; ++n)
                {
                  const Number s = shape_values[tid * nq + n];
                  v0 += s * interpolate_quad_to_boundary(0, n, 0);
                  v1 += s * interpolate_quad_to_boundary(0, n, 1);
                  d0 += s * interpolate_quad_to_boundary(1, n, 0);
                  d1 += s * interpolate_quad_to_boundary(1, n, 1);
                }
              s_db_v0[tid] = v0;
              s_db_v1[tid] = v1;
              s_db_d0[tid] = d0;
              s_db_d1[tid] = d1;
            }
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < n_batches; eb += team_member.league_size())
            {
              const int first_cell = eb * nelmtPerBatch;
              const int c_n        = Kokkos::min(nelmtPerBatch, nelmt - first_cell);

              // Phases of the batch, separated by one team barrier each (8
              // without block Jacobi); the independent steps of the cell and
              // of the neighbors' face values share a phase, and consecutive
              // sum-factorization steps with the same thread to line
              // assignment pass their data in registers.
              //   A: gather + interpolate in z (cell); neighbors' face values
              //      contracted in normal direction (6a)
              //   B: interpolate in y (cell); first tangent (6b)
              //   C: interpolate in x (cell); second tangent / traces (6c)
              //   D: own face values (3), gradients times geometry (4)
              //   E: cell integration (5); face gradients and flux (7, 8)
              //   F: face integration along the tangents (9)
              //   G: lifting (10) + integrate in x
              //   H: integrate in y
              //   I: integrate in z + store / Chebyshev update / restriction
              const Number *S = s_shape_values;
              const auto fv  = [&](const int e) { return uS(e) + 24 * nf; };
              const auto fn  = [&](const int e) { return fv(e) + 6 * nf; };
              const auto ft0 = [&](const int e) { return fv(e) + 12 * nf; };
              const auto ft1 = [&](const int e) { return fv(e) + 18 * nf; };
              const auto cell_of = [&](const int e) {
                return cell_list(list_offset + first_cell + e);
              };
              const auto skip_neighbor = [&](const int f, const int cell) {
                return (cell_faces(0, f, cell) & 2u) != 0 ||
                       cell_faces(2, f, cell) != numbers::invalid_unsigned_int;
              };

              // phase A, cell: thread (j, i) reads the z line of its DoFs
              // and interpolates it: grads[r nm^2 + j nm + i]
              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e    = tid / nm2;
                  const int ji   = tid % nm2;
                  const int cell = cell_of(e);
                  if (contiguous_dofs)
                    {
                      const Number *in = vector_in.data() + dof_indices(0, cell) + ji;
                      for (int k = 0; k < nm; ++k)
                        r_p[k] = in[k * nm2];
                    }
                  else
                    for (int k = 0; k < nm; ++k)
                      {
                        const unsigned int dof_index = dof_indices(k * nm2 + ji, cell);
                        r_p[k] = (dof_index == numbers::invalid_unsigned_int) ?
                                   Number(0) :
                                   vector_in[dof_index];
                      }
                  for (int r = 0; r < nq; ++r)
                    {
                      Number tmp = 0;
                      for (int k = 0; k < nm; ++k)
                        tmp += S[k * nq + r] * r_p[k];
                      grads(e)[r * nm2 + ji] = tmp;
                    }
                }
              // phase A, faces: values and reference normal derivatives of
              // the neighbors at the face DoF positions (b, a), a along the
              // first tangent, into uO / ndO at f nf + b nq + a
              for (int tid = threadIdx; tid < c_n * 6 * nm2; tid += blockSize)
                {
                  const int e    = tid / (6 * nm2);
                  const int f    = (tid % (6 * nm2)) / nm2;
                  const int b    = (tid % nm2) / nm;
                  const int a    = tid % nm;
                  const int cell = cell_of(e);
                  if (skip_neighbor(f, cell))
                    continue;
                  const unsigned int nb_info = cell_faces(1, f, cell);
                  const unsigned int nb      = nb_info >> 3;
                  const int          nb_face = nb_info & 7u;
                  const int          dir     = nb_face / 2;
                  const Number      *db_v    = (nb_face % 2) ? s_db_v1 : s_db_v0;
                  const Number      *db_d    = (nb_face % 2) ? s_db_d1 : s_db_d0;

                  Number    v      = 0, d = 0;
                  const int stride = dir == 0 ? 1 : dir == 1 ? nm : nm2;
                  const int start  = dir == 0 ? (b * nm2 + a * nm) :
                                     dir == 1 ? (b * nm2 + a) :
                                                (b * nm + a);
                  if (contiguous_dofs)
                    {
                      const Number *in = vector_in.data() + dof_indices(0, nb) + start;
                      for (int k = 0; k < nm; ++k)
                        {
                          const Number u = in[k * stride];
                          v += db_v[k] * u;
                          d += db_d[k] * u;
                        }
                    }
                  else
                    for (int k = 0; k < nm; ++k)
                      {
                        const unsigned int dof_index = dof_indices(start + k * stride, nb);
                        const Number       u         = (dof_index == numbers::invalid_unsigned_int) ?
                                                         Number(0) :
                                                         vector_in[dof_index];
                        v += db_v[k] * u;
                        d += db_d[k] * u;
                      }
                  uO(e)[f * nf + b * nq + a]  = v;
                  ndO(e)[f * nf + b * nq + a] = d;
                }
              team_member.team_barrier();

              // phase B, cell: thread (r, i) interpolates in y:
              // grads[nq3 + r nq nm + q nm + i]
              for (int tid = threadIdx; tid < c_n * nq * nm; tid += blockSize)
                {
                  const int e = tid / (nq * nm);
                  const int r = (tid % (nq * nm)) / nm;
                  const int i = tid % nm;
                  for (int j = 0; j < nm; ++j)
                    r_q[j] = grads(e)[r * nm2 + j * nm + i];
                  for (int q = 0; q < nq; ++q)
                    {
                      Number tmp = 0;
                      for (int j = 0; j < nm; ++j)
                        tmp += S[j * nq + q] * r_q[j];
                      grads(e)[nq3 + r * nq * nm + q * nm + i] = tmp;
                    }
                }
              // phase B, faces: interpolate along the first tangent, in place
              // (thread (f, b) owns row b)
              for (int tid = threadIdx; tid < c_n * 6 * nm; tid += blockSize)
                {
                  const int e    = tid / (6 * nm);
                  const int f    = (tid % (6 * nm)) / nm;
                  const int b    = tid % nm;
                  const int cell = cell_of(e);
                  if (skip_neighbor(f, cell))
                    continue;
                  Number *uo  = uO(e) + f * nf + b * nq;
                  Number *ndo = ndO(e) + f * nf + b * nq;
                  for (int a = 0; a < nm; ++a)
                    {
                      r_p[a] = uo[a];
                      r_q[a] = ndo[a];
                    }
                  for (int p = 0; p < nq; ++p)
                    {
                      Number v = 0, d = 0;
                      for (int a = 0; a < nm; ++a)
                        {
                          v += S[a * nq + p] * r_p[a];
                          d += S[a * nq + p] * r_q[a];
                        }
                      uo[p]  = v;
                      ndo[p] = d;
                    }
                }
              team_member.team_barrier();

              // phase C, cell: thread (r, q) interpolates in x: values
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int e = tid / nf;
                  const int r = (tid % nf) / nq;
                  const int q = tid % nq;
                  for (int i = 0; i < nm; ++i)
                    r_r[i] = grads(e)[nq3 + r * nq * nm + q * nm + i];
                  for (int p = 0; p < nq; ++p)
                    {
                      Number tmp = 0;
                      for (int i = 0; i < nm; ++i)
                        tmp += S[i * nq + p] * r_r[i];
                      values(e)[r * nq * nq + q * nq + p] = tmp;
                    }
                }
              // phase C, faces: second tangent, in place (thread (f, p) owns
              // column p), or the received trace
              for (int tid = threadIdx; tid < c_n * 6 * nq; tid += blockSize)
                {
                  const int e    = tid / (6 * nq);
                  const int f    = (tid % (6 * nq)) / nq;
                  const int p    = tid % nq;
                  const int cell = cell_of(e);
                  if ((cell_faces(0, f, cell) & 2u) != 0)
                    continue;
                  Number *uo  = uO(e) + f * nf;
                  Number *ndo = ndO(e) + f * nf;

                  const unsigned int block = cell_faces(2, f, cell);
                  if (block != numbers::invalid_unsigned_int)
                    {
                      const Number *trace = received_traces.data() + std::size_t(block) * 2 * nf;
                      for (int q = 0; q < nq; ++q)
                        {
                          uo[q * nq + p]  = trace[q * nq + p];
                          ndo[q * nq + p] = trace[nf + q * nq + p];
                        }
                      continue;
                    }
                  for (int b = 0; b < nm; ++b)
                    {
                      r_p[b] = uo[b * nq + p];
                      r_q[b] = ndo[b * nq + p];
                    }
                  for (int q = 0; q < nq; ++q)
                    {
                      Number v = 0, d = 0;
                      for (int b = 0; b < nm; ++b)
                        {
                          v += S[b * nq + q] * r_p[b];
                          d += S[b * nq + q] * r_q[b];
                        }
                      uo[q * nq + p]  = v;
                      ndo[q * nq + p] = d;
                    }
                }
              team_member.team_barrier();

              // phase D (step 3): values and reference normal derivatives of the cell on
              // its six faces, face point m2 * nq + m1 as in compute_cell()
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int     e  = tid / nf;
                  const int     m2 = (tid % nf) / nq;
                  const int     m1 = tid % nq;
                  const Number *v  = values(e);
                  for (int n = 0; n < nq; ++n)
                    {
                      r_p[n] = v[m2 * nq * nq + m1 * nq + n];
                      r_q[n] = v[m2 * nq * nq + m1 + n * nq];
                      r_r[n] = v[m2 * nq + m1 + n * nq * nq];
                    }
                  Number val[6] = {}, der[6] = {};
                  for (int n = 0; n < nq; ++n)
                    {
                      val[0] += s_qb_v0[n] * r_p[n];
                      der[0] += s_qb_d0[n] * r_p[n];
                      val[1] += s_qb_v1[n] * r_p[n];
                      der[1] += s_qb_d1[n] * r_p[n];
                      val[2] += s_qb_v0[n] * r_q[n];
                      der[2] += s_qb_d0[n] * r_q[n];
                      val[3] += s_qb_v1[n] * r_q[n];
                      der[3] += s_qb_d1[n] * r_q[n];
                      val[4] += s_qb_v0[n] * r_r[n];
                      der[4] += s_qb_d0[n] * r_r[n];
                      val[5] += s_qb_v1[n] * r_r[n];
                      der[5] += s_qb_d1[n] * r_r[n];
                    }
                  const int idx = m2 * nq + m1;
                  for (int f = 0; f < 6; ++f)
                    {
                      uS(e)[f * nf + idx]  = val[f];
                      ndS(e)[f * nf + idx] = der[f];
                    }
                }
              // no barrier: step 4 reads values(e) and writes grads(e) only

              // phase D (step 4): gradients at the quadrature points times the geometry
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int e    = tid / nf;
                  const int r    = (tid % nf) / nq;
                  const int q    = tid % nq;
                  const int cell = cell_of(e);

                  const std::size_t tensor_offset = std::size_t(cell) * 6 * nq3;

                  const Number *v  = values(e);
                  Number       *g0 = grads(e);
                  Number       *g1 = g0 + nq3;
                  Number       *g2 = g1 + nq3;
                  for (int n = 0; n < nq; n++)
                    {
                      r_p[n] = v[r * nq * nq + q * nq + n];
                      r_q[n] = s_co_grad[n * nq + q];
                      r_r[n] = s_co_grad[n * nq + r];
                    }
                  for (int p = 0; p < nq; ++p)
                    {
                      Number qr = 0, qs = 0, qt = 0;
                      for (int n = 0; n < nq; n++)
                        {
                          qr += s_co_grad[n * nq + p] * r_p[n];
                          qs += r_q[n] * v[r * nq * nq + n * nq + p];
                          qt += r_r[n] * v[n * nq * nq + q * nq + p];
                        }
                      const int local_q_idx = r * nq * nq + q * nq + p;
                      const Number Grr = geometric_transformation_cell[tensor_offset + 0 * nq3 + local_q_idx];
                      const Number Grs = geometric_transformation_cell[tensor_offset + 1 * nq3 + local_q_idx];
                      const Number Grt = geometric_transformation_cell[tensor_offset + 2 * nq3 + local_q_idx];
                      const Number Gss = geometric_transformation_cell[tensor_offset + 3 * nq3 + local_q_idx];
                      const Number Gst = geometric_transformation_cell[tensor_offset + 4 * nq3 + local_q_idx];
                      const Number Gtt = geometric_transformation_cell[tensor_offset + 5 * nq3 + local_q_idx];
                      g0[local_q_idx] = Grr * qr + Grs * qs + Grt * qt;
                      g1[local_q_idx] = Grs * qr + Gss * qs + Gst * qt;
                      g2[local_q_idx] = Grt * qr + Gst * qs + Gtt * qt;
                    }
                }
              team_member.team_barrier();


              // phase E, cell (step 5): integrate with the gradients of the test functions
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int     e  = tid / nf;
                  const int     r  = (tid % nf) / nq;
                  const int     q  = tid % nq;
                  const Number *g0 = grads(e);
                  const Number *g1 = g0 + nq3;
                  const Number *g2 = g1 + nq3;
                  for (int n = 0; n < nq; n++)
                    {
                      r_p[n] = g0[r * nq * nq + q * nq + n];
                      r_q[n] = s_co_grad[q * nq + n];
                      r_r[n] = s_co_grad[r * nq + n];
                    }
                  for (int p = 0; p < nq; ++p)
                    {
                      Number tmp = 0;
                      for (int n = 0; n < nq; ++n)
                        tmp += r_p[n] * s_co_grad[p * nq + n];
                      for (int n = 0; n < nq; ++n)
                        tmp += g1[r * nq * nq + n * nq + p] * r_q[n];
                      for (int n = 0; n < nq; ++n)
                        tmp += g2[n * nq * nq + q * nq + p] * r_r[n];
                      values(e)[r * nq * nq + q * nq + p] = tmp;
                    }
                }

              // phase E, faces (steps 7 and 8 of one face point in one
              // thread): physical normal derivatives on both sides and the
              // flux; the results go to fv, fn, ft0, ft1, so that uS / uO,
              // read at other points of the face, are not overwritten, and
              // the cell integration (step 5 above) runs in the same phase
              for (int tid = threadIdx; tid < c_n * 6 * nf; tid += blockSize)
                {
                  const int e    = tid / (6 * nf);
                  const int f    = (tid % (6 * nf)) / nf;
                  const int q    = (tid % nf) / nq;
                  const int p    = tid % nq;
                  const int idx  = q * nq + p;
                  const int cell = cell_of(e);

                  const unsigned int info     = cell_faces(0, f, cell);
                  const bool         boundary = (info & 2u) != 0;
                  const int          side     = info & 1u;
                  const std::size_t  face     = info >> 2;
                  const int          normal   = f / 2;
                  const int          t0       = lookup_tangents_3d[normal][0];
                  const int          t1       = lookup_tangents_3d[normal][1];
                  const std::size_t  base     = face * 3 * nf;

                  const Number *us = uS(e) + f * nf;
                  const Number *uo = uO(e) + f * nf;

                  Number ds_p = 0, ds_q = 0;
                  for (int n = 0; n < nq; ++n)
                    {
                      ds_p += us[q * nq + n] * s_co_grad[n * nq + p];
                      ds_q += s_co_grad[n * nq + q] * us[n * nq + p];
                    }

                  Number val, gn, gt0, gt1;
                  if (boundary)
                    {
                      const Number gs = ndS(e)[f * nf + idx] * jxn_boundary(base + normal * nf + idx) +
                                        ds_p * jxn_boundary(base + t0 * nf + idx) +
                                        ds_q * jxn_boundary(base + t1 * nf + idx);
                      const Number       u_s         = us[idx];
                      const unsigned int boundary_id = cell_faces(1, f, cell);
                      const Number       u_outer     = boundary_id == 0 ? -u_s : u_s;
                      const Number       g_outer     = boundary_id == 0 ? gs : -gs;
                      const Number       jump        = u_s - u_outer;
                      const Number       average     = Number(0.5) * (gs + g_outer);
                      const Number       rp          = jump * penalty_boundary(face) - average;
                      const Number       rq          = Number(-0.5) * jump;
                      const Number       jxw         = jxw_boundary(face * nf + idx);
                      val = rp * jxw;
                      gn  = rq * jxn_boundary(base + normal * nf + idx) * jxw;
                      gt0 = rq * jxn_boundary(base + t0 * nf + idx) * jxw;
                      gt1 = rq * jxn_boundary(base + t1 * nf + idx) * jxw;
                    }
                  else
                    {
                      Number do_p = 0, do_q = 0;
                      for (int n = 0; n < nq; ++n)
                        {
                          do_p += uo[q * nq + n] * s_co_grad[n * nq + p];
                          do_q += s_co_grad[n * nq + q] * uo[n * nq + p];
                        }
                      const int    other = 1 - side;
                      const Number gs =
                        ndS(e)[f * nf + idx] * jxn_inner(base + normal * nf + idx, side) +
                        ds_p * jxn_inner(base + t0 * nf + idx, side) +
                        ds_q * jxn_inner(base + t1 * nf + idx, side);
                      const Number go =
                        ndO(e)[f * nf + idx] * jxn_inner(base + normal * nf + idx, other) +
                        do_p * jxn_inner(base + t0 * nf + idx, other) +
                        do_q * jxn_inner(base + t1 * nf + idx, other);
                      const Number u_s     = us[idx];
                      const Number u_o     = uo[idx];
                      const Number jump    = side == 0 ? u_s - u_o : u_o - u_s;
                      const Number average = Number(0.5) * (gs + go);
                      const Number rp      = jump * penalty_inner(face) - average;
                      const Number rq      = Number(-0.5) * jump;
                      const Number jxw     = jxw_inner(face * nf + idx, side);
                      val = (side == 0 ? rp : -rp) * jxw;
                      gn  = rq * jxn_inner(base + normal * nf + idx, side) * jxw;
                      gt0 = rq * jxn_inner(base + t0 * nf + idx, side) * jxw;
                      gt1 = rq * jxn_inner(base + t1 * nf + idx, side) * jxw;
                    }
                  fv(e)[f * nf + idx]  = val;
                  fn(e)[f * nf + idx]  = gn;
                  ft0(e)[f * nf + idx] = gt0;
                  ft1(e)[f * nf + idx] = gt1;
                }
              team_member.team_barrier();

              // phase F (step 9): integrate the tangential gradient terms,
              // face value term into grads[f nf]; fn stays
              for (int tid = threadIdx; tid < c_n * 6 * nf; tid += blockSize)
                {
                  const int e = tid / (6 * nf);
                  const int f = (tid % (6 * nf)) / nf;
                  const int q = (tid % nf) / nq;
                  const int p = tid % nq;

                  const Number *gt0 = ft0(e) + f * nf;
                  const Number *gt1 = ft1(e) + f * nf;
                  Number        tmp = fv(e)[f * nf + q * nq + p];
                  for (int n = 0; n < nq; ++n)
                    tmp += s_co_grad[p * nq + n] * gt0[q * nq + n];
                  for (int n = 0; n < nq; ++n)
                    tmp += gt1[n * nq + p] * s_co_grad[q * nq + n];
                  grads(e)[f * nf + q * nq + p] = tmp;
                }
              team_member.team_barrier();

              // phase G (step 10 + first integration step): thread (r, q)
              // lifts the face terms to its x line of quadrature points, adds
              // the cell term and integrates in x: gx[r nq nm + q nm + i], in
              // ft0 / ft1 (read in phase F only)
              static_assert(nm <= 12, "Scratch layout: nq^2 nm <= 12 nf");
              const auto gx = [&](const int e) { return ft0(e); };
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int     e  = tid / nf;
                  const int     r  = (tid % nf) / nq;
                  const int     q  = tid % nq;
                  const Number *ov = grads(e);
                  const Number *od = fn(e);
                  for (int p = 0; p < nq; ++p)
                    {
                      Number sum = values(e)[r * nq * nq + q * nq + p];
                      for (int d = 0; d < 3; ++d)
                        {
                          const int q_idx_face = d == 0 ? r * nq + q : d == 1 ? r * nq + p : q * nq + p;
                          const int n_idx      = d == 0 ? p : d == 1 ? q : r;
                          sum += s_qb_v0[n_idx] * ov[(2 * d) * nf + q_idx_face] +
                                 s_qb_v1[n_idx] * ov[(2 * d + 1) * nf + q_idx_face] +
                                 s_qb_d0[n_idx] * od[(2 * d) * nf + q_idx_face] +
                                 s_qb_d1[n_idx] * od[(2 * d + 1) * nf + q_idx_face];
                        }
                      r_p[p] = sum;
                    }
                  for (int i = 0; i < nm; ++i)
                    {
                      Number tmp = 0;
                      for (int p = 0; p < nq; ++p)
                        tmp += S[i * nq + p] * r_p[p];
                      gx(e)[r * nq * nm + q * nm + i] = tmp;
                    }
                }
              team_member.team_barrier();

              // phase H: thread (r, i) integrates in y: values[r nm^2 + j nm
              // + i]
              for (int tid = threadIdx; tid < c_n * nq * nm; tid += blockSize)
                {
                  const int e = tid / (nq * nm);
                  const int r = (tid % (nq * nm)) / nm;
                  const int i = tid % nm;
                  for (int q = 0; q < nq; ++q)
                    r_q[q] = gx(e)[r * nq * nm + q * nm + i];
                  for (int j = 0; j < nm; ++j)
                    {
                      Number tmp = 0;
                      for (int q = 0; q < nq; ++q)
                        tmp += S[j * nq + q] * r_q[q];
                      values(e)[r * nm2 + j * nm + i] = tmp;
                    }
                }
              team_member.team_barrier();

              // phase I: thread (j, i) integrates in z, A_K x_K of its z line
              // in ax[k]; then the store (step 12)
              Number ax[nm];

              // with block Jacobi, the preconditioned residual: the forward
              // z sweep of the fast diagonalization in registers, x and y
              // sweeps in values (the division by the eigenvalues in the x
              // sweep), the backward z sweep in registers
              if constexpr (use_block_jacobi)
                {
                  const auto &bj = cheby.block_jacobi;
                  for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                    {
                      const int e    = tid / nm2;
                      const int ji   = tid % nm2;
                      const int cell = cell_of(e);
                      for (int r = 0; r < nq; ++r)
                        r_r[r] = values(e)[r * nm2 + ji];
                      for (int k = 0; k < nm; ++k)
                        {
                          Number tmp = 0;
                          for (int r = 0; r < nq; ++r)
                            tmp += S[k * nq + r] * r_r[r];
                          const int          local_idx = k * nm2 + ji;
                          const unsigned int dof_index = contiguous_dofs ?
                                                           dof_indices(0, cell) + local_idx :
                                                           dof_indices(local_idx, cell);
                          ax[k] = dof_index == numbers::invalid_unsigned_int ?
                                    Number(0) :
                                    cheby.rhs[dof_index] - tmp;
                        }
                      const Number *Sz =
                        bj.eigenvectors.data() + std::size_t(bj.index(2, cell)) * nm2;
                      for (int a = 0; a < nm; ++a)
                        {
                          Number sum = 0;
                          for (int k = 0; k < nm; ++k)
                            sum += Sz[k * nm + a] * ax[k];
                          values(e)[a * nm2 + ji] = sum;
                        }
                    }
                  team_member.team_barrier();

                  // sweeps in direction d = 1, 0 (forward), 0, 1 (backward)
                  const auto sweep = [&](const int d, const bool forward)
                  {
                    for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                      {
                        const int e      = tid / nm2;
                        const int l      = tid % nm2;
                        const int cell   = cell_of(e);
                        const int stride = d == 0 ? 1 : nm;
                        const int start  = d == 0 ? l * nm : (l / nm) * nm2 + l % nm;

                        const Number *Sd =
                          bj.eigenvectors.data() + std::size_t(bj.index(d, cell)) * nm2;
                        Number *v = values(e) + start;

                        for (int i = 0; i < nm; ++i)
                          r_p[i] = v[i * stride];
                        for (int a = 0; a < nm; ++a)
                          {
                            Number sum = 0;
                            if (forward)
                              for (int i = 0; i < nm; ++i)
                                sum += Sd[i * nm + a] * r_p[i];
                            else
                              for (int i = 0; i < nm; ++i)
                                sum += Sd[a * nm + i] * r_p[i];
                            if (forward && d == 0)
                              {
                                // x line l = k nm + j: eigenvalue sum of (a, j, k)
                                const Number lambda =
                                  bj.eigenvalues[std::size_t(bj.index(0, cell)) * nm + a] +
                                  bj.eigenvalues[std::size_t(bj.index(1, cell)) * nm + l % nm] +
                                  bj.eigenvalues[std::size_t(bj.index(2, cell)) * nm + l / nm];
                                sum /= lambda;
                              }
                            v[a * stride] = sum;
                          }
                      }
                    team_member.team_barrier();
                  };
                  sweep(1, true);
                  sweep(0, true);
                  sweep(0, false);
                  sweep(1, false);
                }

              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e    = tid / nm2;
                  const int ji   = tid % nm2;
                  const int cell = cell_of(e);
                  if constexpr (use_block_jacobi)
                    {
                      // backward z sweep: ax = P^{-1} r of the z line
                      const auto   &bj = cheby.block_jacobi;
                      const Number *Sz =
                        bj.eigenvectors.data() + std::size_t(bj.index(2, cell)) * nm2;
                      for (int i = 0; i < nm; ++i)
                        r_p[i] = values(e)[i * nm2 + ji];
                      for (int a = 0; a < nm; ++a)
                        {
                          Number sum = 0;
                          for (int i = 0; i < nm; ++i)
                            sum += Sz[a * nm + i] * r_p[i];
                          ax[a] = sum;
                        }
                    }
                  else
                    {
                      for (int r = 0; r < nq; ++r)
                        r_r[r] = values(e)[r * nm2 + ji];
                      for (int k = 0; k < nm; ++k)
                        {
                          Number tmp = 0;
                          for (int r = 0; r < nq; ++r)
                            tmp += S[k * nq + r] * r_r[r];
                          ax[k] = tmp;
                        }
                    }

                  for (int k = 0; k < nm; ++k)
                    {
                      const int          local_idx = k * nm2 + ji;
                      const unsigned int dof_index = contiguous_dofs ?
                                                       dof_indices(0, cell) + local_idx :
                                                       dof_indices(local_idx, cell);
                      if (dof_index == numbers::invalid_unsigned_int)
                        continue;
                      if constexpr (residual_restriction)
                        {
                          const Number       r = restriction.rhs[dof_index] - ax[k];
                          const unsigned int c = restriction.coarse_dofs(local_idx, cell);
                          if (c != numbers::invalid_unsigned_int)
                            {
                              if (restriction.atomic)
                                Kokkos::atomic_add(&restriction.coarse[c], r);
                              else
                                restriction.coarse[c] += r;
                            }
                        }
                      else if (cheby.rhs == nullptr)
                        vector_out[dof_index] = ax[k];
                      else
                        {
                          // same order of operations as deal.II's
                          // PreconditionChebyshev for device vectors
                          Number x_new;
                          if constexpr (use_block_jacobi)
                            x_new = cheby.factor2 * ax[k]; // P^{-1} r
                          else
                            x_new = cheby.factor2 * cheby.diagonal_inverse[dof_index] *
                                    (cheby.rhs[dof_index] - ax[k]);
                          if (cheby.use_old)
                            x_new -= cheby.factor1 * vector_out[dof_index];
                          x_new += (Number(1) + cheby.factor1) * vector_in[dof_index];
                          vector_out[dof_index] = x_new;
                        }
                    }
                }
              // the scratch is reused only by a further batch of this team
              if (eb + team_member.league_size() < n_batches)
                team_member.team_barrier();
            }
        });
      if (fence)
        Kokkos::fence();
    }



    // The values and reference normal derivatives of the owned cell faces(i,
    // 0) on its face faces(i, 1), at the face quadrature points (order as in
    // compute_cell()), computed from the cell's DoFs, into block i of buffer:
    // nq^2 values, then nq^2 normal derivatives. These are the traces that
    // the cell-centric kernel of the neighbor's MPI rank reads. Runs
    // asynchronously.
    template <int dim, int nm, int nq, typename Number>
    void
    compute_face_traces(
      const DeviceView<Number> shape_values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                                     interpolate_quad_to_boundary,
      const DeviceView<Number>       vector_in,
      const DoFIndicesView           dof_indices,
      const Kokkos::View<unsigned int *[2], MemorySpace::Default::kokkos_space> faces,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>          buffer,
      const bool                                                                contiguous_dofs)
    {
      static_assert(dim == 3, "Only implemented for dim == 3");
      static_assert(nm <= nq, "Needs nm <= nq");

      constexpr int nm2 = nm * nm;
      constexpr int nf  = nq * nq;

      const int n_faces = faces.extent(0);
      if (n_faces == 0)
        return;

      constexpr int ssize      = nm * nq + 4 * nm + 2 * nm2 + 2 * nf;
      const int     shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(n_faces, nf);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "BK3::DG::compute_face_traces",
        policy,
        KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch        = (Number *)team_member.team_shmem().get_shmem(shmem_size);
          Number *s_shape_values = scratch;
          Number *s_db_v         = s_shape_values + nm * nq;
          Number *s_db_d         = s_db_v + nm;
          Number *tmp_v          = s_db_d + nm;
          Number *tmp_d          = tmp_v + nm2;
          Number *fast_v         = tmp_d + nm2;
          Number *fast_d         = fast_v + nf;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          const int          i_face = team_member.league_rank();
          const unsigned int cell   = faces(i_face, 0);
          const int          face   = faces(i_face, 1);
          const int          dir    = face / 2;
          const int          side   = face % 2;

          for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
            s_shape_values[tid] = shape_values[tid];
          for (int tid = threadIdx; tid < nm; tid += blockSize)
            {
              Number v = 0, d = 0;
              for (int n = 0; n < nq; ++n)
                {
                  const Number s = shape_values[tid * nq + n];
                  v += s * interpolate_quad_to_boundary(0, n, side);
                  d += s * interpolate_quad_to_boundary(1, n, side);
                }
              s_db_v[tid] = v;
              s_db_d[tid] = d;
            }
          team_member.team_barrier();

          // contract in normal direction, at the face DoF positions (b, a)
          // with a along the first tangent
          for (int tid = threadIdx; tid < nm2; tid += blockSize)
            {
              const int b      = tid / nm;
              const int a      = tid % nm;
              const int stride = dir == 0 ? 1 : dir == 1 ? nm : nm2;
              const int start  = dir == 0 ? (b * nm2 + a * nm) :
                                 dir == 1 ? (b * nm2 + a) :
                                            (b * nm + a);
              Number    v = 0, d = 0;
              for (int k = 0; k < nm; ++k)
                {
                  Number u;
                  if (contiguous_dofs)
                    u = vector_in[dof_indices(0, cell) + start + k * stride];
                  else
                    {
                      const unsigned int dof_index = dof_indices(start + k * stride, cell);
                      u = (dof_index == numbers::invalid_unsigned_int) ? Number(0) :
                                                                          vector_in[dof_index];
                    }
                  v += s_db_v[k] * u;
                  d += s_db_d[k] * u;
                }
              tmp_v[b * nm + a] = v;
              tmp_d[b * nm + a] = d;
            }
          team_member.team_barrier();

          // interpolate along the first tangent
          for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
            {
              const int b = tid / nq;
              const int p = tid % nq;
              Number    v = 0, d = 0;
              for (int a = 0; a < nm; ++a)
                {
                  v += s_shape_values[a * nq + p] * tmp_v[b * nm + a];
                  d += s_shape_values[a * nq + p] * tmp_d[b * nm + a];
                }
              fast_v[b * nq + p] = v;
              fast_d[b * nq + p] = d;
            }
          team_member.team_barrier();

          // interpolate along the second tangent, into the buffer
          for (int tid = threadIdx; tid < nf; tid += blockSize)
            {
              const int q = tid / nq;
              const int p = tid % nq;
              Number    v = 0, d = 0;
              for (int b = 0; b < nm; ++b)
                {
                  v += s_shape_values[b * nq + q] * fast_v[b * nq + p];
                  d += s_shape_values[b * nq + q] * fast_d[b * nq + p];
                }
              buffer(std::size_t(i_face) * 2 * nf + q * nq + p)      = v;
              buffer(std::size_t(i_face) * 2 * nf + nf + q * nq + p) = d;
            }
        });
    }



    // dst = P^{-1} src with the block-Jacobi preconditioner of
    // BlockJacobiData, on the n_cells owned cells, n_cells_per_batch cells
    // per team. Synchronous.
    template <int nm, typename Number>
    void
    apply_block_jacobi(const DeviceView<Number>       src,
                       DeviceView<Number>             dst,
                       const DoFIndicesView           dof_indices,
                       const bool                     contiguous_dofs,
                       const BlockJacobiData<Number> &data,
                       const unsigned int             n_cells,
                       const unsigned int             n_cells_per_batch = 4)
    {
      constexpr int nm2 = nm * nm;
      constexpr int nm3 = nm2 * nm;
      if (n_cells == 0)
        return;

      const int batch     = std::max(1u, std::min(n_cells_per_batch, n_cells));
      const int n_batches = (n_cells + batch - 1) / batch;
      const int shmem     = batch * nm3 * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(n_batches, batch * nm2);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem));

      Kokkos::parallel_for(
        "BK3::DG::apply_block_jacobi",
        policy,
        KOKKOS_LAMBDA(member_type team_member) {
          Number   *scratch    = (Number *)team_member.team_shmem().get_shmem(shmem);
          const int first_cell = team_member.league_rank() * batch;
          const int c_n        = Kokkos::min<int>(batch, int(n_cells) - first_cell);
          const int threadIdx  = team_member.team_rank();
          const int blockSize  = team_member.team_size();

          const auto values  = [&](const int e) { return scratch + e * nm3; };
          const auto cell_of = [&](const int e) { return first_cell + e; };
          const auto dof_of  = [&](const int cell, const int local_idx) -> unsigned int
          {
            return contiguous_dofs ? dof_indices(0, cell) + local_idx :
                                     dof_indices(local_idx, cell);
          };

          for (int tid = threadIdx; tid < c_n * nm3; tid += blockSize)
            {
              const unsigned int dof = dof_of(cell_of(tid / nm3), tid % nm3);
              values(tid / nm3)[tid % nm3] =
                dof == numbers::invalid_unsigned_int ? Number(0) : src[dof];
            }
          team_member.team_barrier();

          apply_fast_diagonalization<nm>(team_member, data, c_n, values, cell_of);

          for (int tid = threadIdx; tid < c_n * nm3; tid += blockSize)
            {
              const unsigned int dof = dof_of(cell_of(tid / nm3), tid % nm3);
              if (dof != numbers::invalid_unsigned_int)
                dst[dof] = values(tid / nm3)[tid % nm3];
            }
        });
      Kokkos::fence();
    }
  } // namespace DG
} // namespace BK3

DEAL_II_NAMESPACE_CLOSE

#endif
