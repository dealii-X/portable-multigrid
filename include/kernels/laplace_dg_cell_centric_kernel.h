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
    template <int nm, int nq>
    constexpr int
    cell_centric_scratch_per_cell()
    {
      constexpr int nq3 = nq * nq * nq;
      constexpr int nf  = nq * nq;
      return nq3 + 3 * nq3 + 4 * 6 * nf;
    }

    template <int nm, int nq>
    constexpr int
    cell_centric_scratch_shared()
    {
      return nm * nq + nq * nq + 4 * nq + 4 * nm;
    }

    template <int dim, int nm, int nq, typename Number>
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
      const bool fence = true)
    {
      if (n_cells == 0)
        return;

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

              // step 1: gather the DoF values of the cell
              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e    = tid / nm2;
                  const int j    = (tid % nm2) / nm;
                  const int i    = tid % nm;
                  const int cell = cell_list(list_offset + first_cell + e);
                  Number   *v    = values(e);
                  if (contiguous_dofs)
                    {
                      const Number *in = vector_in.data() + dof_indices(0, cell);
                      for (int k = 0; k < nm; ++k)
                        v[k * nm2 + j * nm + i] = in[k * nm2 + j * nm + i];
                    }
                  else
                    for (int k = 0; k < nm; ++k)
                      {
                        const int          local_idx = k * nm2 + j * nm + i;
                        const unsigned int dof_index = dof_indices(local_idx, cell);
                        v[local_idx] = (dof_index == numbers::invalid_unsigned_int) ?
                                         Number(0) :
                                         vector_in[dof_index];
                      }
                }
              team_member.team_barrier();

              // step 2: interpolate DoF values to the quadrature points
              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e = tid / nm2;
                  const int k = (tid % nm2) / nm;
                  const int j = tid % nm;
                  for (int i = 0; i < nm; ++i)
                    r_p[i] = values(e)[k * nm2 + j * nm + i];
                  for (int p = 0; p < nq; ++p)
                    {
                      Number tmp = 0;
                      for (int i = 0; i < nm; ++i)
                        tmp += s_shape_values[i * nq + p] * r_p[i];
                      grads(e)[k * nq * nm + j * nq + p] = tmp;
                    }
                }
              team_member.team_barrier();
              for (int tid = threadIdx; tid < c_n * nq * nm; tid += blockSize)
                {
                  const int e = tid / (nq * nm);
                  const int k = (tid % (nq * nm)) / nq;
                  const int p = tid % nq;
                  for (int j = 0; j < nm; ++j)
                    r_q[j] = grads(e)[k * nq * nm + j * nq + p];
                  for (int q = 0; q < nq; ++q)
                    {
                      Number tmp = 0;
                      for (int j = 0; j < nm; ++j)
                        tmp += s_shape_values[j * nq + q] * r_q[j];
                      grads(e)[nq3 + k * nq * nq + q * nq + p] = tmp;
                    }
                }
              team_member.team_barrier();
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int e = tid / nf;
                  const int q = (tid % nf) / nq;
                  const int p = tid % nq;
                  for (int k = 0; k < nm; ++k)
                    r_r[k] = grads(e)[nq3 + k * nq * nq + q * nq + p];
                  for (int r = 0; r < nq; ++r)
                    {
                      Number tmp = 0;
                      for (int k = 0; k < nm; ++k)
                        tmp += s_shape_values[k * nq + r] * r_r[k];
                      values(e)[r * nq * nq + q * nq + p] = tmp;
                    }
                }
              team_member.team_barrier();

              // step 3: values and reference normal derivatives of the cell on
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

              // step 4: gradients at the quadrature points times the geometry
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int e    = tid / nf;
                  const int r    = (tid % nf) / nq;
                  const int q    = tid % nq;
                  const int cell = cell_list(list_offset + first_cell + e);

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

              // step 5: integrate with the gradients of the test functions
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
              team_member.team_barrier();

              // step 6a: values and reference normal derivatives of the
              // neighbors on the shared faces, contracted in normal direction
              // from the neighbor's DoFs, at the face DoF positions (b, a)
              // with a along the first tangent; stored in grads(e)
              for (int tid = threadIdx; tid < c_n * 6 * nm2; tid += blockSize)
                {
                  const int e    = tid / (6 * nm2);
                  const int f    = (tid % (6 * nm2)) / nm2;
                  const int b    = (tid % nm2) / nm;
                  const int a    = tid % nm;
                  const int cell = cell_list(list_offset + first_cell + e);

                  const unsigned int info = cell_faces(0, f, cell);
                  if ((info & 2u) != 0 || cell_faces(2, f, cell) != numbers::invalid_unsigned_int)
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
                  grads(e)[f * nm2 + b * nm + a]           = v;
                  grads(e)[6 * nm2 + f * nm2 + b * nm + a] = d;
                }
              team_member.team_barrier();

              // step 6b: interpolate along the first tangent
              for (int tid = threadIdx; tid < c_n * 6 * nm; tid += blockSize)
                {
                  const int e = tid / (6 * nm);
                  const int f = (tid % (6 * nm)) / nm;
                  const int b = tid % nm;
                  const int cell = cell_list(list_offset + first_cell + e);
                  if ((cell_faces(0, f, cell) & 2u) != 0 ||
                      cell_faces(2, f, cell) != numbers::invalid_unsigned_int)
                    continue;
                  for (int a = 0; a < nm; ++a)
                    {
                      r_p[a] = grads(e)[f * nm2 + b * nm + a];
                      r_q[a] = grads(e)[6 * nm2 + f * nm2 + b * nm + a];
                    }
                  for (int p = 0; p < nq; ++p)
                    {
                      Number v = 0, d = 0;
                      for (int a = 0; a < nm; ++a)
                        {
                          v += s_shape_values[a * nq + p] * r_p[a];
                          d += s_shape_values[a * nq + p] * r_q[a];
                        }
                      uO(e)[f * nf + b * nq + p]  = v;
                      ndO(e)[f * nf + b * nq + p] = d;
                    }
                }
              team_member.team_barrier();

              // step 6c: interpolate along the second tangent, in place
              for (int tid = threadIdx; tid < c_n * 6 * nq; tid += blockSize)
                {
                  const int e = tid / (6 * nq);
                  const int f = (tid % (6 * nq)) / nq;
                  const int p = tid % nq;
                  const int cell = cell_list(list_offset + first_cell + e);
                  if ((cell_faces(0, f, cell) & 2u) != 0)
                    continue;
                  Number *uo  = uO(e) + f * nf;
                  Number *ndo = ndO(e) + f * nf;

                  // neighbor on another MPI rank: its trace was received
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
                          v += s_shape_values[b * nq + q] * r_p[b];
                          d += s_shape_values[b * nq + q] * r_q[b];
                        }
                      uo[q * nq + p]  = v;
                      ndo[q * nq + p] = d;
                    }
                }
              team_member.team_barrier();

              // step 7: physical normal derivatives on both sides, with the
              // tangential derivatives, into G = grads(e): own side at
              // [f * nf], other side at [6 nf + f * nf]
              for (int tid = threadIdx; tid < c_n * 6 * nf; tid += blockSize)
                {
                  const int e    = tid / (6 * nf);
                  const int f    = (tid % (6 * nf)) / nf;
                  const int q    = (tid % nf) / nq;
                  const int p    = tid % nq;
                  const int idx  = q * nq + p;
                  const int cell = cell_list(list_offset + first_cell + e);

                  const unsigned int info     = cell_faces(0, f, cell);
                  const bool         boundary = (info & 2u) != 0;
                  const int          side     = info & 1u;
                  const std::size_t  face     = info >> 2;
                  const int          normal   = f / 2;
                  const int          t0       = lookup_tangents_3d[normal][0];
                  const int          t1       = lookup_tangents_3d[normal][1];

                  const Number *us = uS(e) + f * nf;
                  const Number *uo = uO(e) + f * nf;

                  // derivatives along p (first tangent) and q (second tangent)
                  Number ds_p = 0, ds_q = 0, do_p = 0, do_q = 0;
                  for (int n = 0; n < nq; ++n)
                    {
                      ds_p += us[q * nq + n] * s_co_grad[n * nq + p];
                      ds_q += s_co_grad[n * nq + q] * us[n * nq + p];
                    }
                  if (!boundary)
                    for (int n = 0; n < nq; ++n)
                      {
                        do_p += uo[q * nq + n] * s_co_grad[n * nq + p];
                        do_q += s_co_grad[n * nq + q] * uo[n * nq + p];
                      }

                  Number *G = grads(e);
                  if (boundary)
                    {
                      const std::size_t base = face * 3 * nf;
                      G[f * nf + idx] = ndS(e)[f * nf + idx] * jxn_boundary(base + normal * nf + idx) +
                                        ds_p * jxn_boundary(base + t0 * nf + idx) +
                                        ds_q * jxn_boundary(base + t1 * nf + idx);
                    }
                  else
                    {
                      const std::size_t base  = face * 3 * nf;
                      const int         other = 1 - side;
                      G[f * nf + idx] = ndS(e)[f * nf + idx] * jxn_inner(base + normal * nf + idx, side) +
                                        ds_p * jxn_inner(base + t0 * nf + idx, side) +
                                        ds_q * jxn_inner(base + t1 * nf + idx, side);
                      G[6 * nf + f * nf + idx] =
                        ndO(e)[f * nf + idx] * jxn_inner(base + normal * nf + idx, other) +
                        do_p * jxn_inner(base + t0 * nf + idx, other) +
                        do_q * jxn_inner(base + t1 * nf + idx, other);
                    }
                }
              team_member.team_barrier();

              // step 8: numerical flux and test function terms of the own
              // side: value term into uS, gradient terms into ndS (normal
              // direction), uO (first tangent), ndO (second tangent)
              for (int tid = threadIdx; tid < c_n * 6 * nf; tid += blockSize)
                {
                  const int e    = tid / (6 * nf);
                  const int f    = (tid % (6 * nf)) / nf;
                  const int idx  = tid % nf;
                  const int cell = cell_list(list_offset + first_cell + e);

                  const unsigned int info     = cell_faces(0, f, cell);
                  const bool         boundary = (info & 2u) != 0;
                  const int          side     = info & 1u;
                  const std::size_t  face     = info >> 2;
                  const int          normal   = f / 2;
                  const int          t0       = lookup_tangents_3d[normal][0];
                  const int          t1       = lookup_tangents_3d[normal][1];

                  const Number *G  = grads(e);
                  const Number  us = uS(e)[f * nf + idx];
                  const Number  gs = G[f * nf + idx];

                  Number val, gn, gt0, gt1;
                  if (boundary)
                    {
                      const unsigned int boundary_id = cell_faces(1, f, cell);
                      const Number       u_outer     = boundary_id == 0 ? -us : us;
                      const Number       g_outer     = boundary_id == 0 ? gs : -gs;
                      const Number       jump        = us - u_outer;
                      const Number       average     = Number(0.5) * (gs + g_outer);
                      const Number       rp          = jump * penalty_boundary(face) - average;
                      const Number       rq          = Number(-0.5) * jump;
                      const std::size_t  base        = face * 3 * nf;
                      const Number       jxw         = jxw_boundary(face * nf + idx);
                      val = rp * jxw;
                      gn  = rq * jxn_boundary(base + normal * nf + idx) * jxw;
                      gt0 = rq * jxn_boundary(base + t0 * nf + idx) * jxw;
                      gt1 = rq * jxn_boundary(base + t1 * nf + idx) * jxw;
                    }
                  else
                    {
                      const Number uo      = uO(e)[f * nf + idx];
                      const Number go      = G[6 * nf + f * nf + idx];
                      const Number jump    = side == 0 ? us - uo : uo - us;
                      const Number average = Number(0.5) * (gs + go);
                      const Number rp      = jump * penalty_inner(face) - average;
                      const Number rq      = Number(-0.5) * jump;
                      const std::size_t base = face * 3 * nf;
                      const Number jxw = jxw_inner(face * nf + idx, side);
                      val = (side == 0 ? rp : -rp) * jxw;
                      gn  = rq * jxn_inner(base + normal * nf + idx, side) * jxw;
                      gt0 = rq * jxn_inner(base + t0 * nf + idx, side) * jxw;
                      gt1 = rq * jxn_inner(base + t1 * nf + idx, side) * jxw;
                    }
                  uS(e)[f * nf + idx]  = val;
                  ndS(e)[f * nf + idx] = gn;
                  uO(e)[f * nf + idx]  = gt0;
                  ndO(e)[f * nf + idx] = gt1;
                }
              team_member.team_barrier();

              // step 9: integrate the tangential gradient terms, face value
              // term into G[f * nf], normal derivative term stays in ndS
              for (int tid = threadIdx; tid < c_n * 6 * nf; tid += blockSize)
                {
                  const int e = tid / (6 * nf);
                  const int f = (tid % (6 * nf)) / nf;
                  const int q = (tid % nf) / nq;
                  const int p = tid % nq;

                  const Number *gt0 = uO(e) + f * nf;
                  const Number *gt1 = ndO(e) + f * nf;
                  Number        tmp = uS(e)[f * nf + q * nq + p];
                  for (int n = 0; n < nq; ++n)
                    tmp += s_co_grad[p * nq + n] * gt0[q * nq + n];
                  for (int n = 0; n < nq; ++n)
                    tmp += gt1[n * nq + p] * s_co_grad[q * nq + n];
                  grads(e)[f * nf + q * nq + p] = tmp;
                }
              team_member.team_barrier();

              // step 10: lift the face terms to the cell quadrature points and
              // add them to the cell term
              for (int tid = threadIdx; tid < c_n * nq3; tid += blockSize)
                {
                  const int e  = tid / nq3;
                  const int qc = tid % nq3;
                  const int r  = qc / (nq * nq);
                  const int q  = (qc % (nq * nq)) / nq;
                  const int p  = qc % nq;

                  const Number *ov = grads(e);
                  const Number *od = ndS(e);

                  Number sum = 0;
                  for (int d = 0; d < 3; ++d)
                    {
                      const int q_idx_face = d == 0 ? r * nq + q : d == 1 ? r * nq + p : q * nq + p;
                      const int n_idx      = d == 0 ? p : d == 1 ? q : r;
                      sum += s_qb_v0[n_idx] * ov[(2 * d) * nf + q_idx_face] +
                             s_qb_v1[n_idx] * ov[(2 * d + 1) * nf + q_idx_face] +
                             s_qb_d0[n_idx] * od[(2 * d) * nf + q_idx_face] +
                             s_qb_d1[n_idx] * od[(2 * d + 1) * nf + q_idx_face];
                    }
                  values(e)[qc] += sum;
                }
              team_member.team_barrier();

              // step 11: quadrature points -> DoFs
              for (int tid = threadIdx; tid < c_n * nf; tid += blockSize)
                {
                  const int e = tid / nf;
                  const int q = (tid % nf) / nq;
                  const int p = tid % nq;
                  for (int r = 0; r < nq; ++r)
                    r_r[r] = values(e)[r * nq * nq + q * nq + p];
                  for (int k = 0; k < nm; ++k)
                    {
                      Number tmp = 0;
                      for (int r = 0; r < nq; ++r)
                        tmp += s_shape_values[k * nq + r] * r_r[r];
                      grads(e)[k * nq * nq + q * nq + p] = tmp;
                    }
                }
              team_member.team_barrier();
              for (int tid = threadIdx; tid < c_n * nq * nm; tid += blockSize)
                {
                  const int e = tid / (nq * nm);
                  const int k = (tid % (nq * nm)) / nq;
                  const int p = tid % nq;
                  for (int q = 0; q < nq; ++q)
                    r_q[q] = grads(e)[k * nq * nq + q * nq + p];
                  for (int j = 0; j < nm; ++j)
                    {
                      Number tmp = 0;
                      for (int q = 0; q < nq; ++q)
                        tmp += s_shape_values[j * nq + q] * r_q[q];
                      grads(e)[nq3 + k * nq * nm + j * nq + p] = tmp;
                    }
                }
              team_member.team_barrier();
              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e = tid / nm2;
                  const int k = (tid % nm2) / nm;
                  const int j = tid % nm;
                  for (int p = 0; p < nq; ++p)
                    r_p[p] = grads(e)[nq3 + k * nq * nm + j * nq + p];
                  for (int i = 0; i < nm; ++i)
                    {
                      Number tmp = 0;
                      for (int p = 0; p < nq; ++p)
                        tmp += s_shape_values[i * nq + p] * r_p[p];
                      values(e)[k * nm2 + j * nm + i] = tmp;
                    }
                }
              team_member.team_barrier();

              // step 12: write the cell's entries of the destination vector
              for (int tid = threadIdx; tid < c_n * nm2; tid += blockSize)
                {
                  const int e    = tid / nm2;
                  const int j    = (tid % nm2) / nm;
                  const int i    = tid % nm;
                  const int cell = cell_list(list_offset + first_cell + e);
                  if (contiguous_dofs)
                    {
                      Number *out = vector_out.data() + dof_indices(0, cell);
                      for (int k = 0; k < nm; ++k)
                        out[k * nm2 + j * nm + i] = values(e)[k * nm2 + j * nm + i];
                    }
                  else
                    for (int k = 0; k < nm; ++k)
                      {
                        const int          local_idx = k * nm2 + j * nm + i;
                        const unsigned int dof_index = dof_indices(local_idx, cell);
                        if (dof_index != numbers::invalid_unsigned_int)
                          vector_out[dof_index] = values(e)[local_idx];
                      }
                }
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
  } // namespace DG
} // namespace BK3

DEAL_II_NAMESPACE_CLOSE

#endif
