#ifndef portable_tight_cell_loop_data_h
#define portable_tight_cell_loop_data_h

#include <deal.II/base/index_set.h>
#include <deal.II/base/partitioner.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <memory>
#include <vector>

#include "matrix_free_dealii/portable_batched_cell_loop.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Replaces the partitioner of @p cell_data (deal.II's, locally relevant) by
  // one whose ghosts are the non-owned indices the cell loop reads (after
  // hanging-node and periodic resolution) and the DoFs of the locally owned
  // cells (read by the transfers), and renumbers the DoF indices to it.
  // Owned indices keep their local numbers.
  template <int dim, typename Number>
  void
  use_tight_partitioner(Copy::Portable::internal::batched::CellLoopData<dim, Number> &cell_data,
                        const DoFHandler<dim>                                        &dof_handler)
  {
    const auto relevant = cell_data.partitioner;
    if (relevant == nullptr)
      return;

    const unsigned int n_owned = relevant->locally_owned_size();

    using HostIndices = decltype(Kokkos::create_mirror_view(cell_data.colors[0].dof_indices));
    std::vector<HostIndices>             host;
    std::vector<types::global_dof_index> ghosts;
    for (const auto &data : cell_data.colors)
      {
        host.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), data.dof_indices));
        const auto   &indices = host.back();
        unsigned int *begin   = indices.data();
        for (std::size_t k = 0; k < indices.size(); ++k)
          if (begin[k] != numbers::invalid_unsigned_int && begin[k] >= n_owned)
            ghosts.push_back(relevant->local_to_global(begin[k]));
      }
    std::sort(ghosts.begin(), ghosts.end());
    ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());

    IndexSet read_and_active = DoFTools::extract_locally_active_dofs(dof_handler);
    read_and_active.add_indices(ghosts.begin(), ghosts.end());

    const auto tight =
      std::make_shared<Utilities::MPI::Partitioner>(relevant->locally_owned_range(),
                                                    read_and_active,
                                                    relevant->get_mpi_communicator());

    for (unsigned int color = 0; color < cell_data.colors.size(); ++color)
      {
        auto         &indices = host[color];
        unsigned int *begin   = indices.data();
        for (std::size_t k = 0; k < indices.size(); ++k)
          if (begin[k] != numbers::invalid_unsigned_int && begin[k] >= n_owned)
            begin[k] = tight->global_to_local(relevant->local_to_global(begin[k]));
        Kokkos::deep_copy(cell_data.colors[color].dof_indices, indices);
      }

    cell_data.partitioner = tight;
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
