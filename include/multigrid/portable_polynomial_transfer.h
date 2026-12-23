#ifndef portable_polynomial_transfer_h
#define portable_polynomial_transfer_h

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/read_write_vector.h>

#include <deal.II/matrix_free/constraint_info.h>
#include <deal.II/matrix_free/portable_matrix_free.h> // DeviceVector
#include <deal.II/matrix_free/shape_info.h>

#include <Kokkos_Core.hpp>

#include "base/portable_mg_transfer_base.h"
#include "kernels/bk1_kokkos_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace p_mg_transfer
  {
    template <int dim, typename number>
    struct TransferData
    {
      using TeamHandle =
        Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;

      using SharedView =
        Kokkos::View<number *,
                     MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      TeamHandle team_member;

      const int cell_index;

      const SharedView &prolongation_matrix;

      const Kokkos::View<number **, MemorySpace::Default::kokkos_space> &weights;

      const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> &dof_indices_coarse;

      const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>
        &plain_dof_indices_fine;

      const bool use_coloring;
      /**
       * Memory for dof values.
       */
      SharedView &values_coarse;

      SharedView &values_fine;

      /**
       * Memory for temporary arrays required by the kernel execution.
       */
      SharedView &scratch_pad;
    };


    template <int dim, int p_coarse, int p_fine, typename number, typename Functor>
    struct ApplyCellKernel
    {
      using TeamHandle =
        Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;
      using SharedViewValues =
        Kokkos::View<number *,
                     MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      ApplyCellKernel(
        Functor func,
        const Kokkos::View<number *, MemorySpace::Default::kokkos_space>
          prolongation_matrix_shared_memory,
        const Kokkos::View<number **, MemorySpace::Default::kokkos_space>       weights,
        const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> dof_indices_coarse,
        const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>
                   plain_dof_indices_fine,
        const bool use_coloring,
        const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src,
        LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst)
        : func(func)
        , prolongation_matrix_shared_memory(prolongation_matrix_shared_memory)
        , weights(weights)
        , dof_indices_coarse(dof_indices_coarse)
        , plain_dof_indices_fine(plain_dof_indices_fine)
        , use_coloring(use_coloring)
        , src(src.get_values(), src.locally_owned_size())
        , dst(dst.get_values(), dst.locally_owned_size())
      {}

      Functor func;

      const Kokkos::View<number *, MemorySpace::Default::kokkos_space>
        prolongation_matrix_shared_memory;

      const Kokkos::View<number **, MemorySpace::Default::kokkos_space> weights;

      const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> dof_indices_coarse;

      const Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>
        plain_dof_indices_fine;

      const bool use_coloring;

      const DeviceVector<number> src;
      DeviceVector<number>       dst;

      // Provide the shared memory capacity. This function takes the team_size
      // as an argument, which allows team_size dependent allocations.
      std::size_t
      team_shmem_size(int /*team_size*/) const
      {
        return SharedViewValues::shmem_size(
          Functor::n_local_dofs_coarse +  // coarse dof values
          Functor::n_local_dofs_fine +    // fine dof values
          2 * Functor::n_local_dofs_fine  // at most two tmp vectors of at most
                                          // n_local_dofs_fine size
          + (p_fine + 1) * (p_coarse + 1) // prolongation matrix
        );
      }


      DEAL_II_HOST_DEVICE
      void
      operator()(const TeamHandle &team_member) const
      {
        const int cell_index = team_member.league_rank();

        SharedViewValues values_coarse(team_member.team_shmem(), Functor::n_local_dofs_coarse);

        SharedViewValues values_fine(team_member.team_shmem(), Functor::n_local_dofs_fine);

        SharedViewValues prolongation_matrix_device(team_member.team_shmem(),
                                                    (p_coarse + 1) * (p_fine + 1));

        SharedViewValues scratch_pad(team_member.team_shmem(), Functor::n_local_dofs_fine);

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, (p_coarse + 1) * (p_fine + 1)),
                             [&](const int &i)
                               {
                                 prolongation_matrix_device(i) =
                                   prolongation_matrix_shared_memory(i);
                               });
        team_member.team_barrier();


        TransferData<dim, number> data{team_member,
                                       cell_index,
                                       prolongation_matrix_device,
                                       weights,
                                       dof_indices_coarse,
                                       plain_dof_indices_fine,
                                       use_coloring,
                                       values_coarse,
                                       values_fine,
                                       scratch_pad};

        DeviceVector<number> nonconstdst = dst;
        func(&data, src, nonconstdst);
      }
    };

    template <int dim, int p_coarse, int p_fine, typename number>
    class CellProlongationKernel : public EnableObserverPointer
    {
    public:
      using TeamHandle =
        Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;

      using SharedView =
        Kokkos::View<number *,
                     MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      CellProlongationKernel();

      DEAL_II_HOST_DEVICE void
      operator()(const TransferData<dim, number> *transfer_data,
                 const DeviceVector<number>      &src,
                 DeviceVector<number>            &dst) const;

      static const unsigned int n_local_dofs_coarse = Utilities::pow(p_coarse + 1, dim);
      static const unsigned int n_local_dofs_fine   = Utilities::pow(p_fine + 1, dim);
    };

    template <int dim, int p_coarse, int p_fine, typename number>
    CellProlongationKernel<dim, p_coarse, p_fine, number>::CellProlongationKernel()
    {}

    template <int dim, int p_coarse, int p_fine, typename number>
    DEAL_II_HOST_DEVICE void
    CellProlongationKernel<dim, p_coarse, p_fine, number>::operator()(
      const TransferData<dim, number> *transfer_data,
      const DeviceVector<number>      &src,
      DeviceVector<number>            &dst) const
    {
      const int   cell_id     = transfer_data->cell_index;
      const auto &team_member = transfer_data->team_member;

      const auto &prolongation_matrix = transfer_data->prolongation_matrix;

      auto &values_coarse = transfer_data->values_coarse;
      auto &values_fine   = transfer_data->values_fine;
      auto &scratch_pad   = transfer_data->scratch_pad;

      // read coarse dof values
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_coarse),
                           [&](const int &i)
                             {
                               if (transfer_data->dof_indices_coarse(i, cell_id) ==
                                   numbers::invalid_unsigned_int)
                                 values_coarse(i) = 0.;
                               else
                                 values_coarse(i) =
                                   src[transfer_data->dof_indices_coarse(i, cell_id)];
                             });
      team_member.team_barrier();

      // apply kernel in each direction
      if constexpr (dim == 2)
        {
          constexpr int temp_size = (p_coarse + 1) * (p_fine + 1);
          auto          tmp       = Kokkos::subview(scratch_pad, Kokkos::make_pair(0, temp_size));

          {
            constexpr int Ni = p_coarse + 1;
            constexpr int Nj = p_fine + 1;
            constexpr int Nk = p_coarse + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<2>, TeamHandle>(team_member, Ni, Nj);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j)
                                   {
                                     const int base_kernel   = j;
                                     const int stride_kernel = p_fine + 1;

                                     const int base_coarse   = i * Nk;
                                     const int stride_coarse = 1;

                                     number sum = prolongation_matrix(base_kernel) *
                                                  values_coarse(base_coarse);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              values_coarse(base_coarse + k * stride_coarse);

                                     const int index_tmp = i * Nj + j;

                                     tmp(index_tmp) = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_fine + 1;
            constexpr int Nk = p_coarse + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<2>, TeamHandle>(team_member, Ni, Nj);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j)
                                   {
                                     const int base_kernel   = j;
                                     const int stride_kernel = p_fine + 1;

                                     const int base_tmp   = i;
                                     const int stride_tmp = p_fine + 1;

                                     number sum = prolongation_matrix(base_kernel) * tmp(base_tmp);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp(base_tmp + k * stride_tmp);

                                     const int index_fine    = i + j * Ni;
                                     values_fine(index_fine) = sum;
                                   });
          }

          team_member.team_barrier();
        }
      else if constexpr (dim == 3)
        {
          constexpr int temp1_size = Utilities::pow(p_coarse + 1, 2) * (p_fine + 1),
                        temp2_size = Utilities::pow(p_fine + 1, 2) * (p_coarse + 1);
          auto          tmp1       = Kokkos::subview(scratch_pad, Kokkos::make_pair(0, temp1_size));
          auto          tmp2 =
            Kokkos::subview(scratch_pad, Kokkos::make_pair(temp1_size, temp1_size + temp2_size));

          {
            constexpr int Ni = p_coarse + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nm = p_fine + 1;
            constexpr int Nk = p_coarse + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m;
                                     const int stride_kernel = p_fine + 1;

                                     const int base_coarse   = (i * Nj + j) * Nk;
                                     const int stride_coarse = 1;

                                     number sum = prolongation_matrix(base_kernel) *
                                                  values_coarse(base_coarse);

                                     for (int k = 1; k < Nk; ++k)
                                       {
                                         sum +=
                                           prolongation_matrix(base_kernel + k * stride_kernel) *
                                           values_coarse(base_coarse + k * stride_coarse);
                                       }

                                     const int index_tmp1 = (i * Nj + j) * Nm + m;
                                     tmp1(index_tmp1)     = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nm = p_fine + 1;
            constexpr int Nk = p_coarse + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m;
                                     const int stride_kernel = p_fine + 1;

                                     const int base_tmp1   = i + j * Ni * Nk;
                                     const int stride_tmp1 = p_fine + 1;

                                     number sum =
                                       prolongation_matrix(base_kernel) * tmp1(base_tmp1);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp1(base_tmp1 + k * stride_tmp1);

                                     const int index_tmp2 = i + (j * Nm + m) * Ni;
                                     tmp2(index_tmp2)     = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_fine + 1;
            constexpr int Nm = p_fine + 1;
            constexpr int Nk = p_coarse + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m;
                                     const int stride_kernel = p_fine + 1;

                                     const int base_tmp2   = i * Nj + j;
                                     const int stride_tmp2 = Utilities::pow(p_fine + 1, 2);

                                     number sum =
                                       prolongation_matrix(base_kernel) * tmp2(base_tmp2);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp2(base_tmp2 + k * stride_tmp2);

                                     const int index_fine    = (i + m * Ni) * Nj + j;
                                     values_fine(index_fine) = sum;
                                   });
          }
          team_member.team_barrier();
        }

      // apply weights
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_fine),
                           [&](const int &i)
                             { values_fine(i) *= transfer_data->weights(i, cell_id); });
      team_member.team_barrier();

      // distribute fine dofs values
      if (transfer_data->use_coloring)
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_fine),
                             [&](const int &i)
                               {
                                 dst[transfer_data->plain_dof_indices_fine(i, cell_id)] +=
                                   values_fine(i);
                               });
      else
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_fine),
                             [&](const int &i)
                               {
                                 Kokkos::atomic_add(
                                   &dst[transfer_data->plain_dof_indices_fine(i, cell_id)],
                                   values_fine(i));
                               });
      team_member.team_barrier();
    }

    template <int dim, int p_coarse, int p_fine, typename number>
    class CellRestrictionKernel : public EnableObserverPointer
    {
    public:
      using DistributedVectorType =
        LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;

      using TeamHandle =
        Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;

      using SharedView =
        Kokkos::View<number *,
                     MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;


      CellRestrictionKernel();

      DEAL_II_HOST_DEVICE void
      operator()(const TransferData<dim, number> *transfer_data,
                 const DeviceVector<number>      &src,
                 DeviceVector<number>            &dst) const;

      static const unsigned int n_local_dofs_coarse = Utilities::pow(p_coarse + 1, dim);
      static const unsigned int n_local_dofs_fine   = Utilities::pow(p_fine + 1, dim);
    };

    template <int dim, int p_coarse, int p_fine, typename number>
    CellRestrictionKernel<dim, p_coarse, p_fine, number>::CellRestrictionKernel()
    {}

    template <int dim, int p_coarse, int p_fine, typename number>
    DEAL_II_HOST_DEVICE void
    CellRestrictionKernel<dim, p_coarse, p_fine, number>::operator()(
      const TransferData<dim, number> *transfer_data,
      const DeviceVector<number>      &src,
      DeviceVector<number>            &dst) const
    {
      const int   cell_id     = transfer_data->cell_index;
      const auto &team_member = transfer_data->team_member;

      const auto &prolongation_matrix = transfer_data->prolongation_matrix;

      auto &values_coarse = transfer_data->values_coarse;
      auto &values_fine   = transfer_data->values_fine;
      auto &scratch_pad   = transfer_data->scratch_pad;

      // read fine dof values
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_fine),
                           [&](const int &i)
                             {
                               values_fine(i) =
                                 src[transfer_data->plain_dof_indices_fine(i, cell_id)];
                             });
      team_member.team_barrier();

      // apply weights
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_fine),
                           [&](const int &i)
                             { values_fine(i) *= transfer_data->weights(i, cell_id); });
      team_member.team_barrier();

      // apply kernel in each direction
      if constexpr (dim == 2)
        {
          constexpr int temp_size = (p_coarse + 1) * (p_fine + 1);
          auto          tmp       = Kokkos::subview(scratch_pad, Kokkos::make_pair(0, temp_size));

          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nk = p_fine + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<2>, TeamHandle>(team_member, Ni, Nj);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j)
                                   {
                                     const int base_kernel   = j * (p_fine + 1);
                                     const int stride_kernel = 1;

                                     const int base_fine   = i;
                                     const int stride_fine = p_fine + 1;

                                     number sum =
                                       prolongation_matrix(base_kernel) * values_fine(base_fine);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              values_fine(base_fine + k * stride_fine);

                                     const int index_tmp = i + j * Ni;

                                     tmp(index_tmp) = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_coarse + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nk = p_fine + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<2>, TeamHandle>(team_member, Ni, Nj);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j)
                                   {
                                     const int base_kernel   = j * (p_fine + 1);
                                     const int stride_kernel = 1;

                                     const int base_tmp   = i * Nk;
                                     const int stride_tmp = 1;

                                     number sum = prolongation_matrix(base_kernel) * tmp(base_tmp);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp(base_tmp + k * stride_tmp);

                                     const int index_coarse = i * Nj + j;

                                     values_coarse(index_coarse) = sum;
                                   });
          }
          team_member.team_barrier();
        }
      else if constexpr (dim == 3)
        {
          constexpr int temp1_size = Utilities::pow(p_fine + 1, 2) * (p_coarse + 1),
                        temp2_size = Utilities::pow(p_coarse + 1, 2) * (p_fine + 1);
          auto          tmp1       = Kokkos::subview(scratch_pad, Kokkos::make_pair(0, temp1_size));
          auto          tmp2 =
            Kokkos::subview(scratch_pad, Kokkos::make_pair(temp1_size, temp1_size + temp2_size));
          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_fine + 1;
            constexpr int Nm = p_coarse + 1;
            constexpr int Nk = p_fine + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m * (p_fine + 1);
                                     const int stride_kernel = 1;

                                     const int base_fine   = i * Nj + j;
                                     const int stride_fine = Utilities::pow(p_fine + 1, 2);

                                     number sum =
                                       prolongation_matrix(base_kernel) * values_fine(base_fine);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              values_fine(base_fine + k * stride_fine);

                                     const int index_tmp1 = (i + m * Ni) * Nj + j;
                                     tmp1(index_tmp1)     = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_fine + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nm = p_coarse + 1;
            constexpr int Nk = p_fine + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);
            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m * (p_fine + 1);
                                     const int stride_kernel = 1;

                                     const int base_tmp1   = i + j * Ni * Nk;
                                     const int stride_tmp1 = p_fine + 1;

                                     number sum =
                                       prolongation_matrix(base_kernel) * tmp1(base_tmp1);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp1(base_tmp1 + k * stride_tmp1);

                                     const int index_tmp2 = i + (j * Nm + m) * Ni;
                                     tmp2(index_tmp2)     = sum;
                                   });
          }

          team_member.team_barrier();

          {
            constexpr int Ni = p_coarse + 1;
            constexpr int Nj = p_coarse + 1;
            constexpr int Nm = p_coarse + 1;
            constexpr int Nk = p_fine + 1;

            auto thread_policy =
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle>(team_member, Ni, Nj, Nm);

            Kokkos::parallel_for(thread_policy,
                                 [&](const int i, const int j, const int m)
                                   {
                                     const int base_kernel   = m * (p_fine + 1);
                                     const int stride_kernel = 1;

                                     const int base_tmp2   = (i * Nj + j) * Nk;
                                     const int stride_tmp2 = 1;

                                     number sum =
                                       prolongation_matrix(base_kernel) * tmp2(base_tmp2);

                                     for (int k = 1; k < Nk; ++k)
                                       sum += prolongation_matrix(base_kernel + k * stride_kernel) *
                                              tmp2(base_tmp2 + k * stride_tmp2);

                                     const int index_coarse      = (i * Nj + j) * Nm + m;
                                     values_coarse(index_coarse) = sum;
                                   });
          }

          team_member.team_barrier();
        }

      // distribute coarse dofs values
      if (transfer_data->use_coloring)
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_local_dofs_coarse),
                             [&](const int &i)
                               {
                                 if (transfer_data->dof_indices_coarse(i, cell_id) !=
                                     numbers::invalid_unsigned_int)
                                   dst[transfer_data->dof_indices_coarse(i, cell_id)] +=
                                     values_coarse(i);
                               });
      else
        Kokkos::parallel_for(
          Kokkos::TeamThreadRange(team_member, n_local_dofs_coarse),
          [&](const int &i)
            {
              if (transfer_data->dof_indices_coarse(i, cell_id) != numbers::invalid_unsigned_int)
                Kokkos::atomic_add(&dst[transfer_data->dof_indices_coarse(i, cell_id)],
                                   values_coarse(i));
            });
      team_member.team_barrier();
    }
  } // namespace p_mg_transfer

  template <int dim, int p_coarse, int p_fine, typename number>
  class PolynomialTransfer : public MGTransferBase<dim, number>
  {
  public:
    PolynomialTransfer();

    void
    prolongate_and_add(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const override;

    void
    restrict_and_add(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const override;

    void
    interpolate(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const override;

    using MGTransferBase<dim, number>::reinit;

    // Periodic slaves are replaced by the masters of the operators, and the
    // constraints say which DoFs are fixed (also more than in the operators).
    // Slaves in src are not read, those in dst left unchanged; interpolate()
    // sets them too.
    void
    reinit(const OperatorInfoBase<dim>     &op_coarse,
           const OperatorInfoBase<dim>     &op_fine,
           const AffineConstraints<number> &constraints_coarse,
           const AffineConstraints<number> &constraints_fine) override;

    // the 1D prolongation matrix, (i * (p_fine + 1) + j): fine node j of the
    // coarse function i, for the fused residual restriction of the fine
    // operator (LaplaceOperatorBK3::setup_residual_restriction())
    const Kokkos::View<number *, MemorySpace::Default::kokkos_space> &
    get_prolongation_matrix_1d() const
    {
      return prolongation_matrix_1d;
    }

    // the coarse DoF indices per color, the cells in the order of the colored
    // graph of the fine operator; invalid for constrained coarse DoFs
    const std::vector<Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>> &
    get_dof_indices_coarse() const
    {
      return dof_indices_coarse;
    }

  private:
    void
    prolongate_and_add_internal(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const;

    void
    restrict_and_add_internal(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const;

    void
    setup_weights_and_dof_indices();

    // the data of interpolate(), built at its first call
    void
    setup_interpolation() const;

    // the restriction kernel with the 1d interpolation matrix, unit weights
    // and all coarse DoFs: adds, per cell, the fine function at the coarse
    // nodes
    void
    add_interpolated(
      LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const;

    ObserverPointer<const OperatorInfoBase<dim>> operator_info_coarse;
    ObserverPointer<const OperatorInfoBase<dim>> operator_info_fine;

    ObserverPointer<const AffineConstraints<number>> constraints_fine;
    ObserverPointer<const AffineConstraints<number>> constraints_coarse;

    Kokkos::View<number *, MemorySpace::Default::kokkos_space> prolongation_matrix_1d;

    std::vector<Kokkos::View<int *, MemorySpace::Default::kokkos_space>> cell_lists_fine_to_coarse;

    std::vector<Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>>
      dof_indices_coarse;

    std::vector<Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>>
      plain_dof_indices_fine;

    std::vector<Kokkos::View<number **, MemorySpace::Default::kokkos_space>> weights_view_kokkos;

    // interpolate(): [coarse node][fine dof] in 1d, the coarse DoF
    // indices without the constraints, weights 1, and 1 / (number of cells
    // adding to a coarse DoF)
    mutable Kokkos::View<number *, MemorySpace::Default::kokkos_space> interpolation_matrix_1d;
    mutable std::vector<Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>>
      plain_dof_indices_coarse;
    mutable std::vector<Kokkos::View<number **, MemorySpace::Default::kokkos_space>> unit_weights;
    mutable LinearAlgebra::distributed::Vector<number, MemorySpace::Default> inverse_multiplicity;

    // vector-valued elements: the kernels see each (cell, component) as a
    // scalar cell, column cell * n_components + c of the index arrays
    unsigned int n_components = 1;
  };

  template <int dim, int p_coarse, int p_fine, typename number>
  PolynomialTransfer<dim, p_coarse, p_fine, number>::PolynomialTransfer()
  {}

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::prolongate_and_add(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    this->prolongate_and_add_internal(dst, src);
  }

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::restrict_and_add(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    this->restrict_and_add_internal(dst, src);
  }

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::prolongate_and_add_internal(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    MemorySpace::Default::kokkos_space::execution_space exec;
    using Functor = p_mg_transfer::CellProlongationKernel<dim, p_coarse, p_fine, number>;

    DeviceVector<number> src_device(src.get_values(), src.locally_owned_size()),
      dst_device(dst.get_values(), dst.locally_owned_size());

    const auto &colored_graph = operator_info_fine->get_colored_graph();

    const unsigned int n_colors = colored_graph.size();

    constexpr bool is_serial =
      std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value;

    unsigned int numBlocks       = numbers::invalid_unsigned_int;
    unsigned int threadsPerBlock = numbers::invalid_unsigned_int;
    if (is_serial)
      {
        numBlocks       = 1u;
        threadsPerBlock = 1u;
      }

    // helper to process one color
    auto do_color = [&](const unsigned int color)
      {
        const auto n_cells = colored_graph[color].size();

        if (n_cells > 0)
          {
            BK1::Parallel::KokkosProlongationBatchedKernelAbstracted<dim, p_coarse + 1, p_fine + 1, number>(
              this->prolongation_matrix_1d,
              src_device,
              dst_device,
              this->dof_indices_coarse[color],
              this->plain_dof_indices_fine[color],
              this->weights_view_kokkos[color],
              n_cells * n_components,
              numBlocks,
              threadsPerBlock);
          }
      };

    if (operator_info_fine->use_overlap_communication_computation())
      {
        src.update_ghost_values_start(0);

        // In parallel, it's possible that some processors do not own any
        // cells.
        if (colored_graph.size() > 0 && colored_graph[0].size() > 0)
          do_color(0);

        src.update_ghost_values_finish();

        // In serial this color does not exist because there are no ghost
        // cells
        if (colored_graph.size() > 1 && colored_graph[1].size() > 0)
          {
            do_color(1);

            // We need a synchronization point because we don't want
            // device-aware MPI to start the MPI communication until the
            // kernel is done.
            Kokkos::fence();
          }

        // When the mesh is coarse it is possible that some processors do
        // not own any cells; see buffered_ghost_exchange for the ordering
        if (buffered_ghost_exchange && colored_graph.size() > 2 && colored_graph[2].size() > 0)
          do_color(2);

        dst.compress_start(0, VectorOperation::add);

        if (!buffered_ghost_exchange && colored_graph.size() > 2 && colored_graph[2].size() > 0)
          do_color(2);

        dst.compress_finish(VectorOperation::add);
      }
    else
      {
        src.update_ghost_values();

        DeviceVector<number> src_device(src.get_values(), src.size()),
          dst_device(dst.get_values(), dst.locally_owned_size());

        // Execute the loop on the cells
        for (unsigned int color = 0; color < n_colors; ++color)
          {
            if (colored_graph[color].size() > 0)
              do_color(color);
          }
        dst.compress(VectorOperation::add);
      }
    src.zero_out_ghost_values();
  }

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::restrict_and_add_internal(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    MemorySpace::Default::kokkos_space::execution_space exec;
    using Functor = p_mg_transfer::CellRestrictionKernel<dim, p_coarse, p_fine, number>;

    const auto &colored_graph = operator_info_fine->get_colored_graph();

    const unsigned int n_colors = colored_graph.size();

    DeviceVector<number> src_device(src.get_values(), src.locally_owned_size()),
      dst_device(dst.get_values(), dst.locally_owned_size());

    constexpr bool is_serial =
      std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value;

    unsigned int numBlocks       = numbers::invalid_unsigned_int;
    unsigned int threadsPerBlock = numbers::invalid_unsigned_int;
    if (is_serial)
      {
        numBlocks       = 1u;
        threadsPerBlock = 1u;
      }

    auto do_color = [&](const unsigned int color)
      {
        const auto n_cells = colored_graph[color].size();

        if (n_cells > 0)
          {
            BK1::Parallel::KokkosRestrictionBatchedKernelAbstracted<dim, p_coarse + 1, p_fine + 1, number>(
              this->prolongation_matrix_1d,
              src_device,
              dst_device,
              this->dof_indices_coarse[color],
              this->plain_dof_indices_fine[color],
              this->weights_view_kokkos[color],
              n_cells * n_components,
              numBlocks,
              threadsPerBlock);
          }
      };


    if (operator_info_fine->use_overlap_communication_computation())
      {
        src.update_ghost_values_start(0);

        // In parallel, it's possible that some processors do not own any
        // cells.
        if (colored_graph.size() > 0 && colored_graph[0].size() > 0)
          do_color(0);

        src.update_ghost_values_finish();

        // In serial this color does not exist because there are no ghost
        // cells
        if (colored_graph.size() > 1 && colored_graph[1].size() > 0)
          {
            do_color(1);

            // We need a synchronization point because we don't want
            // device-aware MPI to start the MPI communication until the
            // kernel is done.
            Kokkos::fence();
          }

        // When the mesh is coarse it is possible that some processors do
        // not own any cells; see buffered_ghost_exchange for the ordering
        if (buffered_ghost_exchange && colored_graph.size() > 2 && colored_graph[2].size() > 0)
          do_color(2);

        dst.compress_start(0, VectorOperation::add);

        if (!buffered_ghost_exchange && colored_graph.size() > 2 && colored_graph[2].size() > 0)
          do_color(2);

        dst.compress_finish(VectorOperation::add);
      }
    else
      {
        src.update_ghost_values();

        // Execute the loop on the cells
        for (unsigned int color = 0; color < n_colors; ++color)
          {
            if (colored_graph[color].size() > 0)
              do_color(color);
          }

        dst.compress(VectorOperation::add);
      }
    src.zero_out_ghost_values();
  }

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::add_interpolated(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    const auto &colored_graph = operator_info_fine->get_colored_graph();

    constexpr bool is_serial =
      std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value;
    const unsigned int numBlocks       = is_serial ? 1u : numbers::invalid_unsigned_int;
    const unsigned int threadsPerBlock = is_serial ? 1u : numbers::invalid_unsigned_int;

    src.update_ghost_values();

    DeviceVector<number> src_device(src.get_values(), src.locally_owned_size()),
      dst_device(dst.get_values(), dst.locally_owned_size());

    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      if (colored_graph[color].size() > 0)
        BK1::Parallel::
          KokkosRestrictionBatchedKernelAbstracted<dim, p_coarse + 1, p_fine + 1, number>(
            this->interpolation_matrix_1d,
            src_device,
            dst_device,
            this->plain_dof_indices_coarse[color],
            this->plain_dof_indices_fine[color],
            this->unit_weights[color],
            colored_graph[color].size() * n_components,
            numBlocks,
            threadsPerBlock);
    Kokkos::fence();

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();
  }



  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::interpolate(
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<number, MemorySpace::Default> &src) const
  {
    if (interpolation_matrix_1d.size() == 0)
      setup_interpolation();

    dst = 0.;
    add_interpolated(dst, src);
    dst.scale(inverse_multiplicity);
  }



  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::setup_interpolation() const
  {
    using DeviceSpace = MemorySpace::Default::kokkos_space;

    // 1. coarse nodal values of a fine function in 1d, lexicographic
    {
      const FE_Q<1> fe_coarse_1d(p_coarse);
      const FE_Q<1> fe_fine_1d(p_fine);

      // vertex 0, line DoFs, vertex 1
      const auto lexicographic = [](const FE_Q<1> &fe)
      {
        std::vector<unsigned int> numbering(fe.n_dofs_per_cell());
        numbering[0] = 0;
        for (unsigned int i = 0; i < fe.dofs_per_line; ++i)
          numbering[i + 1] = 2 + i;
        numbering[fe.n_dofs_per_cell() - 1] = 1;
        return numbering;
      };
      const auto numbering_coarse = lexicographic(fe_coarse_1d);
      const auto numbering_fine   = lexicographic(fe_fine_1d);

      FullMatrix<number> matrix(fe_coarse_1d.n_dofs_per_cell(), fe_fine_1d.n_dofs_per_cell());
      FETools::get_interpolation_matrix(fe_fine_1d, fe_coarse_1d, matrix);

      Kokkos::View<number *, Kokkos::HostSpace> host("interpolation_matrix_1d",
                                                     matrix.m() * matrix.n());
      for (unsigned int i = 0, k = 0; i < matrix.m(); ++i)
        for (unsigned int j = 0; j < matrix.n(); ++j, ++k)
          host(k) = matrix(numbering_coarse[i], numbering_fine[j]);
      interpolation_matrix_1d = Kokkos::create_mirror_view_and_copy(DeviceSpace(), host);
    }

    // 2. coarse DoF indices as in setup_weights_and_dof_indices(), none
    //    left out (periodic slaves included), and weights 1
    const auto        &dof_handler_coarse   = operator_info_coarse->get_dof_handler();
    const auto        &fe_coarse            = dof_handler_coarse.get_fe();
    const auto        &colored_graph_coarse = operator_info_coarse->get_colored_graph();
    const auto        &partitioner_coarse   = operator_info_coarse->get_vector_partitioner();
    const unsigned int n_colors             = colored_graph_coarse.size();

    const unsigned int n_dofs_per_cell_coarse = fe_coarse.n_dofs_per_cell();
    const unsigned int n_scalar_dofs_coarse   = n_dofs_per_cell_coarse / n_components;

    std::vector<unsigned int> lex_numbering_coarse;
    {
      const Quadrature<1> dummy_quadrature(std::vector<Point<1>>(1, Point<1>()));
      dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info;
      shape_info.reinit(dummy_quadrature, fe_coarse, 0);
      lex_numbering_coarse = shape_info.lexicographic_numbering;
    }

    plain_dof_indices_coarse.assign(n_colors, {});
    unit_weights.assign(n_colors, {});
    std::vector<types::global_dof_index> local_dof_indices(n_dofs_per_cell_coarse);
    for (unsigned int color = 0; color < n_colors; ++color)
      {
        const auto        &graph   = colored_graph_coarse[color];
        const unsigned int n_cells = graph.size();
        if (n_cells == 0)
          continue;

        plain_dof_indices_coarse[color] =
          Kokkos::View<unsigned int **, DeviceSpace>("plain_dof_indices_coarse_" +
                                                       std::to_string(color),
                                                     n_scalar_dofs_coarse,
                                                     n_cells * n_components);
        auto host = Kokkos::create_mirror_view(plain_dof_indices_coarse[color]);

        for (unsigned int cell_id = 0; cell_id < n_cells; ++cell_id)
          {
            typename DoFHandler<dim>::cell_iterator cell =
              graph[cell_id]->as_dof_handler_iterator(dof_handler_coarse);
            cell->get_dof_indices(local_dof_indices);
            for (unsigned int i = 0; i < n_dofs_per_cell_coarse; ++i)
              {
                const types::global_dof_index global = local_dof_indices[lex_numbering_coarse[i]];
                host(i % n_scalar_dofs_coarse, cell_id * n_components + i / n_scalar_dofs_coarse) =
                  partitioner_coarse ? partitioner_coarse->global_to_local(global) : global;
              }
          }
        Kokkos::deep_copy(plain_dof_indices_coarse[color], host);

        unit_weights[color] =
          Kokkos::View<number **, DeviceSpace>("unit_weights_" + std::to_string(color),
                                               weights_view_kokkos[color].extent(0),
                                               weights_view_kokkos[color].extent(1));
        Kokkos::deep_copy(unit_weights[color], number(1.));
      }
    Kokkos::fence();

    // 3. the interpolant of 1 counts the cells of a coarse DoF
    LinearAlgebra::distributed::Vector<number, MemorySpace::Default> ones;
    ones.reinit(operator_info_fine->get_vector_partitioner());
    inverse_multiplicity.reinit(partitioner_coarse);
    ones                 = 1.;
    inverse_multiplicity = 0.;
    add_interpolated(inverse_multiplicity, ones);
    {
      // on the host: no device lambda in a private member function (nvcc)
      const IndexSet                        &owned = dof_handler_coarse.locally_owned_dofs();
      LinearAlgebra::ReadWriteVector<number> rw(owned);
      rw.import_elements(inverse_multiplicity, VectorOperation::insert);
      for (const auto i : owned)
        rw(i) = (rw(i) > number(0.5)) ? number(1.) / rw(i) : number(0.);
      inverse_multiplicity.import_elements(rw, VectorOperation::insert);
    }
  }



  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::reinit(
    const OperatorInfoBase<dim>     &op_coarse,
    const OperatorInfoBase<dim>     &op_fine,
    const AffineConstraints<number> &constraints_coarse,
    const AffineConstraints<number> &constraints_fine)
  {
    this->operator_info_coarse = &op_coarse;
    this->operator_info_fine   = &op_fine;

    this->constraints_coarse = &constraints_coarse;
    this->constraints_fine   = &constraints_fine;

    auto &colored_graph_coarse = this->operator_info_coarse->get_colored_graph();

    const auto &colored_graph_fine = this->operator_info_fine->get_colored_graph();

    const unsigned int n_colors = colored_graph_fine.size();

    Assert(n_colors == colored_graph_coarse.size(),
           ExcMessage("Coarse and fine levels must have the same number of colors"));

    FE_Q<1> fe_coarse_1d(p_coarse);
    FE_Q<1> fe_fine_1d(p_fine);

    // lexicographic renumbering in 1d
    std::vector<unsigned int> renumbering_fine(fe_fine_1d.n_dofs_per_cell());

    renumbering_fine[0] = 0;
    for (unsigned int i = 0; i < fe_fine_1d.dofs_per_line; ++i)
      renumbering_fine[i + fe_fine_1d.n_dofs_per_vertex()] =
        GeometryInfo<1>::vertices_per_cell * fe_fine_1d.n_dofs_per_vertex() + i;

    if (fe_fine_1d.n_dofs_per_vertex() > 0)
      renumbering_fine[fe_fine_1d.n_dofs_per_cell() - fe_fine_1d.n_dofs_per_vertex()] =
        fe_fine_1d.n_dofs_per_vertex();

    std::vector<unsigned int> renumbering_coarse(fe_coarse_1d.n_dofs_per_cell());

    renumbering_coarse[0] = 0;
    for (unsigned int i = 0; i < fe_coarse_1d.dofs_per_line; ++i)
      renumbering_coarse[i + fe_coarse_1d.n_dofs_per_vertex()] =
        GeometryInfo<1>::vertices_per_cell * fe_coarse_1d.n_dofs_per_vertex() + i;

    if (fe_coarse_1d.n_dofs_per_vertex() > 0)
      renumbering_coarse[fe_coarse_1d.n_dofs_per_cell() - fe_coarse_1d.n_dofs_per_vertex()] =
        fe_coarse_1d.n_dofs_per_vertex();

    FullMatrix<number> matrix(fe_fine_1d.n_dofs_per_cell(), fe_coarse_1d.n_dofs_per_cell());

    // 1d prolongation matrix
    FETools::get_projection_matrix(fe_coarse_1d, fe_fine_1d, matrix);

    this->prolongation_matrix_1d = Kokkos::View<number *, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("prolongation_matrix_1d_" + std::to_string(p_coarse) + "_to_" +
                           std::to_string(p_fine),
                         Kokkos::WithoutInitializing),
      fe_coarse_1d.n_dofs_per_cell() * fe_fine_1d.n_dofs_per_cell());

    auto prolongation_matrix_1d_view = Kokkos::create_mirror_view(this->prolongation_matrix_1d);

    for (unsigned int i = 0, k = 0; i < fe_coarse_1d.n_dofs_per_cell(); ++i)
      for (unsigned int j = 0; j < fe_fine_1d.n_dofs_per_cell(); ++j, ++k)
        prolongation_matrix_1d_view[k] = matrix(renumbering_fine[j], renumbering_coarse[i]);

    Kokkos::deep_copy(this->prolongation_matrix_1d, prolongation_matrix_1d_view);
    Kokkos::fence();

    setup_weights_and_dof_indices();

    // the data of interpolate() belongs to the previous operators
    interpolation_matrix_1d = {};
    plain_dof_indices_coarse.clear();
    unit_weights.clear();
  }

  template <int dim, int p_coarse, int p_fine, typename number>
  void
  PolynomialTransfer<dim, p_coarse, p_fine, number>::setup_weights_and_dof_indices()
  {
    const auto &dof_handler_fine   = operator_info_fine->get_dof_handler();
    const auto &dof_handler_coarse = operator_info_coarse->get_dof_handler();
    const auto &fe_fine            = dof_handler_fine.get_fe();
    const auto &fe_coarse          = dof_handler_coarse.get_fe();

    const auto &colored_graph_fine   = operator_info_fine->get_colored_graph();
    const auto &colored_graph_coarse = operator_info_coarse->get_colored_graph();

    const unsigned int n_colors = colored_graph_fine.size();

    Assert(n_colors == colored_graph_coarse.size(),
           ExcMessage("Portable matrix free objects must have the same number of colors"));

    for (const auto &[op, constraints] : {std::make_pair(operator_info_fine, constraints_fine),
                                          std::make_pair(operator_info_coarse, constraints_coarse)})
      for (const auto &[slave, master] : make_periodic_masters(op->get_dof_handler(), *constraints))
        AssertThrow(op->get_periodic_master(slave) == master,
                    ExcMessage("Periodicity constraints that the operator does not have"));

    const unsigned int n_dofs_per_cell_fine   = fe_fine.n_dofs_per_cell();
    const unsigned int n_dofs_per_cell_coarse = fe_coarse.n_dofs_per_cell();

    std::vector<unsigned int> lex_numbering_fine(n_dofs_per_cell_fine);
    std::vector<unsigned int> lex_numbering_coarse(n_dofs_per_cell_coarse);

    {
      const Quadrature<1> dummy_quadrature(std::vector<Point<1>>(1, Point<1>()));
      dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info;

      shape_info.reinit(dummy_quadrature, fe_fine, 0);
      lex_numbering_fine = shape_info.lexicographic_numbering;
    }

    {
      const Quadrature<1> dummy_quadrature(std::vector<Point<1>>(1, Point<1>()));
      dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info;

      shape_info.reinit(dummy_quadrature, fe_coarse, 0);
      lex_numbering_coarse = shape_info.lexicographic_numbering;
    }

    // ShapeInfo numbers the components one after the other
    n_components = fe_fine.n_components();
    AssertDimension(fe_coarse.n_components(), n_components);
    AssertDimension(lex_numbering_fine.size(), n_dofs_per_cell_fine);
    AssertDimension(lex_numbering_coarse.size(), n_dofs_per_cell_coarse);
    const unsigned int n_scalar_dofs_fine   = n_dofs_per_cell_fine / n_components;
    const unsigned int n_scalar_dofs_coarse = n_dofs_per_cell_coarse / n_components;

    // lexicographic fine DoF indices, cell after cell in colored-graph order,
    // periodic slaves replaced by their masters (also for the weights)
    std::vector<types::global_dof_index> fine_indices_lex;

    // setup weights
    {
      // the colored graph holds the locally owned cells
      unsigned int n_cells_fine = 0;
      for (const auto &graph : colored_graph_fine)
        n_cells_fine += graph.size();

      dealii::internal::MatrixFreeFunctions::
        ConstraintInfo<dim, VectorizedArray<number>, types::global_dof_index>
          constraint_info_fine;


      constraint_info_fine.reinit(dof_handler_fine, n_cells_fine);

      constraint_info_fine.set_locally_owned_indices(dof_handler_fine.locally_owned_dofs());

      std::vector<types::global_dof_index> local_dof_indices_fine(n_dofs_per_cell_fine);
      std::vector<types::global_dof_index> local_dof_indices_lex_fine(n_dofs_per_cell_fine);

      // the fine cells are visited once; the later loops read these indices
      fine_indices_lex.resize(static_cast<std::size_t>(n_cells_fine) * n_dofs_per_cell_fine);

      int cell_counter = 0;

      for (unsigned int color = 0; color < n_colors; ++color)
        for (const auto &cell : colored_graph_fine[color])
          {
            cell->get_dof_indices(local_dof_indices_fine);

            for (unsigned int i = 0; i < n_dofs_per_cell_fine; ++i)
              local_dof_indices_lex_fine[i] = local_dof_indices_fine[lex_numbering_fine[i]];

            for (auto &index : local_dof_indices_lex_fine)
              index = operator_info_fine->get_periodic_master(index);

            std::copy(local_dof_indices_lex_fine.begin(),
                      local_dof_indices_lex_fine.end(),
                      fine_indices_lex.begin() +
                        static_cast<std::size_t>(cell_counter) * n_dofs_per_cell_fine);

            constraint_info_fine.read_dof_indices(cell_counter, local_dof_indices_lex_fine, {});
            ++cell_counter;
          }

      std::shared_ptr<const Utilities::MPI::Partitioner> partitioner_fine =
        constraint_info_fine.finalize(dof_handler_fine.get_mpi_communicator());

      LinearAlgebra::distributed::Vector<number> weight_vector;
      weight_vector.reinit(partitioner_fine);

      for (const auto i : constraint_info_fine.dof_indices)
        weight_vector.local_element(i) += 1.0;

      weight_vector.compress(VectorOperation::add);

      for (unsigned int i = 0; i < weight_vector.locally_owned_size(); ++i)
        if (weight_vector.local_element(i) > 0)
          weight_vector.local_element(i) = 1.0 / weight_vector.local_element(i);

      // ... clear constrained indices
      for (const auto &constrained_dofs : constraints_fine->get_lines())
        if (weight_vector.locally_owned_elements().is_element(constrained_dofs.index))
          weight_vector[constrained_dofs.index] = 0.0;

      weight_vector.update_ghost_values();

      weights_view_kokkos.clear();
      weights_view_kokkos.resize(n_colors);

      std::size_t first_cell = 0;
      for (unsigned int color = 0; color < n_colors; ++color)
        {
          if (colored_graph_fine[color].size() > 0)
            {
              const auto &graph = colored_graph_fine[color];

              weights_view_kokkos[color] =
                Kokkos::View<number **, MemorySpace::Default::kokkos_space>(
                  Kokkos::view_alloc("weights_" + std::to_string(color),
                                     Kokkos::WithoutInitializing),
                  n_scalar_dofs_fine,
                  graph.size() * n_components);

              auto weights_view_host = Kokkos::create_mirror_view(weights_view_kokkos[color]);

              for (unsigned int cell_id = 0; cell_id < graph.size(); ++cell_id)
                for (unsigned int c = 0; c < n_components; ++c)
                  for (unsigned int i = 0; i < n_scalar_dofs_fine; ++i)
                    weights_view_host(i, cell_id * n_components + c) =
                      weight_vector[fine_indices_lex[(first_cell + cell_id) * n_dofs_per_cell_fine +
                                                     c * n_scalar_dofs_fine + i]];
              Kokkos::deep_copy(weights_view_kokkos[color], weights_view_host);
              Kokkos::fence();
            }
          first_cell += colored_graph_fine[color].size();
        }
    }
    // setup coarse dof indices
    {
      std::vector<types::global_dof_index> local_dof_indices_coarse(n_dofs_per_cell_coarse);
      std::vector<types::global_dof_index> subdomain_dof_indices_coarse(n_dofs_per_cell_coarse);

      this->dof_indices_coarse.clear();
      this->dof_indices_coarse.resize(n_colors);

      const auto &partitioner_coarse = operator_info_coarse->get_vector_partitioner();

      for (unsigned int color = 0; color < n_colors; ++color)
        {
          if (colored_graph_coarse[color].size() > 0)
            {
              const auto        &graph   = colored_graph_coarse[color];
              const unsigned int n_cells = graph.size();

              this->dof_indices_coarse[color] =
                Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
                  Kokkos::view_alloc("dof_indices_coarse_" + std::to_string(color),
                                     Kokkos::WithoutInitializing),
                  n_scalar_dofs_coarse,
                  n_cells * n_components);

              auto dof_indices_coarse_host =
                Kokkos::create_mirror_view(this->dof_indices_coarse[color]);

              for (unsigned int cell_id = 0; cell_id < n_cells; ++cell_id)
                {
                  auto triacell = graph[cell_id];

                  typename DoFHandler<dim>::cell_iterator cell =
                    triacell->as_dof_handler_iterator(dof_handler_coarse);

                  cell->get_dof_indices(local_dof_indices_coarse);

                  triacell->get_dof_indices(subdomain_dof_indices_coarse);

                  for (unsigned int i = 0; i < n_dofs_per_cell_coarse; ++i)
                    {
                      local_dof_indices_coarse[i] =
                        operator_info_coarse->get_periodic_master(local_dof_indices_coarse[i]);
                      subdomain_dof_indices_coarse[i] =
                        operator_info_coarse->get_periodic_master(subdomain_dof_indices_coarse[i]);
                    }

                  if (partitioner_coarse)
                    for (auto &index : local_dof_indices_coarse)
                      index = partitioner_coarse->global_to_local(index);

                  for (unsigned int i = 0; i < n_dofs_per_cell_coarse; ++i)
                    {
                      const auto global_dof = local_dof_indices_coarse[lex_numbering_coarse[i]];

                      const auto subdomain_local_dof =
                        subdomain_dof_indices_coarse[lex_numbering_coarse[i]];

                      const unsigned int column =
                        cell_id * n_components + i / n_scalar_dofs_coarse;
                      if (constraints_coarse->is_constrained(subdomain_local_dof))
                        dof_indices_coarse_host(i % n_scalar_dofs_coarse, column) =
                          numbers::invalid_unsigned_int;
                      else
                        dof_indices_coarse_host(i % n_scalar_dofs_coarse, column) = global_dof;
                    }
                }
              Kokkos::deep_copy(this->dof_indices_coarse[color], dof_indices_coarse_host);
              Kokkos::fence();
            }
        }
    }

    // setup fine plain dof indices
    {
      this->plain_dof_indices_fine.clear();
      this->plain_dof_indices_fine.resize(n_colors);

      const auto &partitioner_fine = operator_info_fine->get_vector_partitioner();

      std::size_t first_cell = 0;
      for (unsigned int color = 0; color < n_colors; ++color)
        {
          if (colored_graph_fine[color].size() > 0)
            {
              const auto        &graph   = colored_graph_fine[color];
              const unsigned int n_cells = graph.size();

              this->plain_dof_indices_fine[color] =
                Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
                  Kokkos::view_alloc("plain_dof_indices_fine_" + std::to_string(color),
                                     Kokkos::WithoutInitializing),
                  n_scalar_dofs_fine,
                  n_cells * n_components);

              auto plain_dof_indices_fine_host =
                Kokkos::create_mirror_view(this->plain_dof_indices_fine[color]);

              for (unsigned int cell_id = 0; cell_id < n_cells; ++cell_id)
                for (unsigned int i = 0; i < n_dofs_per_cell_fine; ++i)
                  {
                    const types::global_dof_index index =
                      fine_indices_lex[(first_cell + cell_id) * n_dofs_per_cell_fine + i];
                    plain_dof_indices_fine_host(i % n_scalar_dofs_fine,
                                                cell_id * n_components + i / n_scalar_dofs_fine) =
                      partitioner_fine ? partitioner_fine->global_to_local(index) : index;
                  }
              Kokkos::deep_copy(this->plain_dof_indices_fine[color], plain_dof_indices_fine_host);
              Kokkos::fence();
            }
          first_cell += colored_graph_fine[color].size();
        }
    }
  }

  

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
