#ifndef laplace_dg_diagonal_kernel_h
#define laplace_dg_diagonal_kernel_h

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace DGDiagonal
  {
    // Diagonal of the SIPG operator of LaplaceOperatorDG without unit vectors,
    // one team per owned cell. With phi_i = prod_d phi_{i_d}, 1d tables
    // S_qk = phi_k(x_q), S'_qk = phi_k'(x_q) and the stored G_q = J^{-1} J^{-T} JxW:
    //   cell: D_i = sum_{j<=l} (2 - delta_jl) sum_q G_q[j][l] prod_d (M_j.M_l)_d[q_d][i_d],
    //         (M_j.M_l)_d = S.S, S.S' or S'.S' for 0, 1 or 2 of j, l equal to d;
    //   face (normal direction a, end e of the own side, c = stored J^{-1} n):
    //         D_i += sum_q (sigma' phi_i^2 - tau' phi_i c . grad phi_i) JxW
    //              = s_e(i_a)^2 (T_0 - T_t)[i_t] - s_e(i_a) s'_e(i_a) T_a[i_t],
    //         T_0, T_a, T_t the tangential integrals of sigma' JxW, tau' c_a JxW
    //         (with S.S) and tau' c_t JxW (with S.S' in direction t);
    //         inner faces sigma' = sigma, tau' = +1 (minus side) or -1 (plus side,
    //         whose stored c is J_+^{-1} n_-), Dirichlet faces sigma' = 2 sigma,
    //         tau' = 2.
    template <int dim, int n, int nq, typename Number>
    struct SIPGDiagonalKernel
    {
      static_assert(dim == 2 || dim == 3, "Only dim = 2, 3.");

      using MemSpace    = MemorySpace::Default::kokkos_space;
      using ExecSpace   = MemSpace::execution_space;
      using TeamHandle  = Kokkos::TeamPolicy<ExecSpace>::member_type;
      using ScratchView = Kokkos::
        View<Number *, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      static constexpr int n_dofs      = Utilities::pow(n, dim);
      static constexpr int n_q         = Utilities::pow(nq, dim);
      static constexpr int n_q_face    = Utilities::pow(nq, dim - 1);
      static constexpr int n_dofs_face = Utilities::pow(n, dim - 1);
      static constexpr int n_buffer    = Utilities::pow(n > nq ? n : nq, dim);
      static constexpr int n_sym       = dim * (dim + 1) / 2;

      // face kinds in cell_face_kind
      static constexpr int minus_side = 0, plus_side = 1, dirichlet = 2, no_face = -1;

      // S.S, S.S', S'.S', each [k * nq + q]
      Kokkos::View<Number *, MemSpace> tables;
      // phi_k(e) at [e * n + k], phi_k'(e) at [(2 + e) * n + k]
      Kokkos::View<Number *, MemSpace> end_values;

      Kokkos::View<Number *, MemSpace>        geometry;
      Kokkos::View<unsigned int **, MemSpace> dof_indices;

      Kokkos::View<Number *[2], MemSpace> jac_x_n_inner;
      Kokkos::View<Number *[2], MemSpace> jxw_inner;
      Kokkos::View<Number *, MemSpace>    penalty_inner;
      Kokkos::View<Number *, MemSpace>    jac_x_n_boundary;
      Kokkos::View<Number *, MemSpace>    jxw_boundary;
      Kokkos::View<Number *, MemSpace>    penalty_boundary;

      // per owned cell and face number: face index and kind
      Kokkos::View<unsigned int **, MemSpace> cell_face_index;
      Kokkos::View<int **, MemSpace>          cell_face_kind;

      Kokkos::View<Number *, MemSpace> diagonal;

      static std::size_t
      scratch_size()
      {
        return ScratchView::shmem_size(2 * n_buffer + n_dofs + 3 * n_dofs_face);
      }

      // out = in contracted with the table in direction dir (q -> k);
      // in has sizes s0, s1, s2, out the same with n in direction dir
      template <int dir>
      KOKKOS_INLINE_FUNCTION static void
      contract(const TeamHandle &team,
               const Number     *table,
               const Number     *in,
               Number           *out,
               const int         s0,
               const int         s1,
               const int         s2)
      {
        const int o0        = (dir == 0) ? n : s0;
        const int o1        = (dir == 1) ? n : s1;
        const int o2        = (dir == 2) ? n : s2;
        const int stride_in = (dir == 0) ? 1 : ((dir == 1) ? s0 : s0 * s1);

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, o0 * o1 * o2),
                             [&](const int idx)
                             {
                               const int i0   = idx % o0;
                               const int i1   = (idx / o0) % o1;
                               const int i2   = idx / (o0 * o1);
                               const int k    = (dir == 0) ? i0 : ((dir == 1) ? i1 : i2);
                               const int base = ((dir == 0) ? 0 : i0) + ((dir == 1) ? 0 : i1) * s0 +
                                                ((dir == 2) ? 0 : i2) * s0 * s1;

                               Number sum = 0;
                               for (int q = 0; q < nq; ++q)
                                 sum += table[k * nq + q] * in[base + q * stride_in];
                               out[idx] = sum;
                             });
        team.team_barrier();
      }

      // contracts the input in a over the first n_dirs directions with
      // table_of_dir[d]; returns the buffer holding the result
      KOKKOS_INLINE_FUNCTION static Number *
      integrate(const TeamHandle &team,
                const Number     *table_of_dir[3],
                Number           *a,
                Number           *b,
                const int         n_dirs,
                int               s0,
                int               s1,
                int               s2)
      {
        Number *in  = a;
        Number *out = b;
        for (int d = 0; d < n_dirs; ++d)
          {
            if (d == 0)
              {
                contract<0>(team, table_of_dir[0], in, out, s0, s1, s2);
                s0 = n;
              }
            else if (d == 1)
              {
                contract<1>(team, table_of_dir[1], in, out, s0, s1, s2);
                s1 = n;
              }
            else
              {
                contract<2>(team, table_of_dir[2], in, out, s0, s1, s2);
                s2 = n;
              }
            Number *tmp = in;
            in          = out;
            out         = tmp;
          }
        return in;
      }

      KOKKOS_INLINE_FUNCTION void
      operator()(const TeamHandle &team) const
      {
        const int cell = team.league_rank();

        ScratchView scratch(team.team_scratch(0), 2 * n_buffer + n_dofs + 3 * n_dofs_face);
        Number     *buf_a = scratch.data();
        Number     *buf_b = buf_a + n_buffer;
        Number     *diag  = buf_b + n_buffer;
        Number     *t_0   = diag + n_dofs;
        Number     *t_a   = t_0 + n_dofs_face;
        Number     *t_t   = t_a + n_dofs_face;

        const Number *ss   = tables.data();
        const Number *ssd  = ss + n * nq;
        const Number *sdsd = ssd + n * nq;

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs),
                             [&](const int i) { diag[i] = 0; });

        // cell term
        {
          int c = 0;
          for (int j = 0; j < dim; ++j)
            for (int l = j; l < dim; ++l, ++c)
              {
                const Number      factor = (j == l) ? 1 : 2;
                const std::size_t base =
                  (static_cast<std::size_t>(cell) * n_sym + c) * static_cast<std::size_t>(n_q);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_q),
                                     [&](const int q) { buf_a[q] = factor * geometry(base + q); });
                team.team_barrier();

                const Number *table_of_dir[3];
                for (int d = 0; d < dim; ++d)
                  {
                    const int n_equal = (d == j) + (d == l);
                    table_of_dir[d]   = (n_equal == 0) ? ss : ((n_equal == 1) ? ssd : sdsd);
                  }

                const Number *result =
                  integrate(team, table_of_dir, buf_a, buf_b, dim, nq, nq, (dim == 3) ? nq : 1);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs),
                                     [&](const int i) { diag[i] += result[i]; });
                team.team_barrier();
              }
        }

        // face terms
        for (int face_no = 0; face_no < 2 * dim; ++face_no)
          {
            const int kind = cell_face_kind(cell, face_no);
            if (kind == no_face)
              continue;

            const unsigned int face = cell_face_index(cell, face_no);
            const int          a    = face_no / 2;
            const int          e    = face_no % 2;
            const int          side = (kind == plus_side) ? 1 : 0;
            const Number       tau  = (kind == dirichlet) ? 2 : ((kind == minus_side) ? 1 : -1);
            const Number       sigma =
              (kind == dirichlet) ? 2 * penalty_boundary(face) : penalty_inner(face);
            const int t_dir0 = (a == 0) ? 1 : 0;
            const int t_dir1 = (a == 2) ? 1 : 2;

            // weight at face point q (lexicographic in the tangential directions)
            const auto weight = [&](const int q, const int which)
            {
              Number jxw, c;
              if (kind == dirichlet)
                {
                  jxw = jxw_boundary(face * n_q_face + q);
                  c =
                    (which < 0) ? Number(0) : jac_x_n_boundary((face * dim + which) * n_q_face + q);
                }
              else
                {
                  jxw = jxw_inner(face * n_q_face + q, side);
                  c   = (which < 0) ? Number(0) :
                                      jac_x_n_inner((face * dim + which) * n_q_face + q, side);
                }
              return (which < 0) ? sigma * jxw : tau * c * jxw;
            };

            // which < 0: sigma' JxW, else tau' c_which JxW
            const auto tangential_integral = [&](const int which, const int derivative_dir)
            {
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_q_face),
                                   [&](const int q) { buf_a[q] = weight(q, which); });
              team.team_barrier();

              const Number *table_of_dir[3] = {ss, ss, ss};
              if (derivative_dir >= 0)
                table_of_dir[derivative_dir] = ssd;

              return integrate(
                team, table_of_dir, buf_a, buf_b, dim - 1, nq, (dim == 3) ? nq : 1, 1);
            };

            {
              const Number *r = tangential_integral(-1, -1);
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs_face),
                                   [&](const int i) { t_0[i] = r[i]; });
              team.team_barrier();
            }
            {
              const Number *r = tangential_integral(a, -1);
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs_face),
                                   [&](const int i) { t_a[i] = r[i]; });
              team.team_barrier();
            }
            for (int t = 0; t < dim - 1; ++t)
              {
                const Number *r = tangential_integral((t == 0) ? t_dir0 : t_dir1, t);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs_face),
                                     [&](const int i)
                                     { t_t[i] = (t == 0) ? r[i] : t_t[i] + r[i]; });
                team.team_barrier();
              }

            const Number *s_e  = end_values.data() + e * n;
            const Number *ds_e = end_values.data() + (2 + e) * n;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs),
                                 [&](const int i)
                                 {
                                   int comp[3] = {i % n, (i / n) % n, (dim == 3) ? i / (n * n) : 0};
                                   const int i_a = comp[a];
                                   const int i_t =
                                     (dim == 3) ? comp[t_dir0] + n * comp[t_dir1] : comp[t_dir0];
                                   diag[i] += s_e[i_a] * s_e[i_a] * (t_0[i_t] - t_t[i_t]) -
                                              s_e[i_a] * ds_e[i_a] * t_a[i_t];
                                 });
            team.team_barrier();
          }

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_dofs),
                             [&](const int i)
                             {
                               const unsigned int index = dof_indices(i, cell);
                               if (index != numbers::invalid_unsigned_int)
                                 diagonal(index) = diag[i];
                             });
      }
    };
  } // namespace DGDiagonal
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
