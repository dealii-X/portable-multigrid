#ifndef portable_momentum_operator_rt_h
#define portable_momentum_operator_rt_h

#include <deal.II/base/enable_observer_pointer.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/shape_info.h>
#include <deal.II/matrix_free/tensor_product_kernels.h>

#include <Kokkos_Array.hpp>
#include <Kokkos_Core.hpp>

#include <memory>
#include <type_traits>

#include "kernels/kokkos_kernels_rt_abstracted.h"
#include "matrix_free/portable_shape_info.h"



DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace RT
  {
    template <int dim, typename Number = double>
    class RaviartThomasOperatorBase : public EnableObserverPointer
    {
    public:
      using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

      using KokkosScratchSpace =
        MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space;

      using ViewValues =
        Kokkos::View<Number *, KokkosScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      RaviartThomasOperatorBase() = default;


      template <typename OtherNumber>
      void
      reinit(const Mapping<dim>                   &mapping,
             const DoFHandler<dim>                &dof_handler,
             const AffineConstraints<OtherNumber> &constraints,
             const Quadrature<1>                  &quadrature)
      {
        this->mapping     = &mapping;
        this->dof_handler = &dof_handler;
        this->quadrature  = &quadrature;

        const FiniteElement<dim> &fe = dof_handler.get_fe();

        AssertThrow(dynamic_cast<const FE_RaviartThomasNodal<dim> *>(&fe),
                    ExcMessage("This class only works for Raviart-Thomas elements."));


        this->shape_info_cpu.reinit(quadrature, fe);

        AssertDimension(shape_info_cpu.data.size(), 2);

        this->shape_info[0].reinit(shape_info_cpu.data[0]);
        this->shape_info[1].reinit(shape_info_cpu.data[1]);

        // calculate the number of cells
        n_cells = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          if (cell->is_locally_owned())
            ++n_cells;

        {
          const MPI_Comm comm = dof_handler.get_mpi_communicator();

          IndexSet locally_owned_dofs = dof_handler.locally_owned_dofs();

          unsigned int n_constrained_locally_owned_dofs = 0;
          for (const auto &line : constraints.get_lines())
            if (locally_owned_dofs.is_element(line.index))
              ++n_constrained_locally_owned_dofs;

          const types::global_dof_index n_unconstrained_owned_dofs =
            locally_owned_dofs.n_elements() - n_constrained_locally_owned_dofs;

          // Assign DoF numbers for the unconstrained degrees of freedom only
          std::pair<types::global_dof_index, types::global_dof_index> positions =
            Utilities::MPI::partial_and_total_sum(n_unconstrained_owned_dofs, comm);

          std::vector<types::global_dof_index> dof_numbers(locally_owned_dofs.n_elements(),
                                                           numbers::invalid_dof_index);
          types::global_dof_index              counter = positions.first;
          for (unsigned int i = 0; i < n_unconstrained_owned_dofs; ++i)
            dof_numbers[i] = counter++;

          // Extract ghost entries for which we need to query the numbers from
          // remote processes - we do not know the start indices of the
          // respective processes even though we could query the DoF index owner
          // through the triangulation, so we need to perform a lookup anyway
          // and do that by a ghost exchange of all data. While there, also
          // extract a compressed representation, taking the first number on
          // each entity (face, cell) in global index space, which we later
          // translate to local numbers


          std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);
          std::vector<types::global_dof_index> lexicographic_dof_indices(fe.dofs_per_cell);

          const std::vector<unsigned int> &lexicographic_numbering =
            shape_info_cpu.lexicographic_numbering;

          // We store the start of the indices per each geometric entity (first
          // 2*dim faces and then the cell dofs).
          std::vector<std::array<types::global_dof_index, 2 * dim + 1>> dof_indices_per_entity(
            n_cells);

          std::vector<types::global_dof_index> ghost_indices;

          unsigned int cell_counter = 0;

          for (const auto &cell : dof_handler.active_cell_iterators())
            {
              if (cell->is_locally_owned())
                {
                  cell->get_dof_indices(local_dof_indices);

                  // Adjust dof indices due to periodicity
                  for (types::global_dof_index &a : local_dof_indices)
                    {
                      const auto line = constraints.get_constraint_entries(a);
                      if (line != nullptr && line->size() == 1 && (*line)[0].second == Number(1.0))
                        a = (*line)[0].first;
                    }

                  for (types::global_dof_index a : local_dof_indices)
                    if (!locally_owned_dofs.is_element(a) && !constraints.is_constrained(a))
                      ghost_indices.push_back(a);

                  const unsigned int dofs_per_face = fe.dofs_per_face;

                  for (unsigned int f = 0; f < 2 * dim; ++f)
                    {
                      for (unsigned int i = 0; i < dofs_per_face; ++i)
                        AssertThrow(local_dof_indices[f * dofs_per_face + i] ==
                                      local_dof_indices[f * dofs_per_face] + i,
                                    ExcInternalError());

                      dof_indices_per_entity[cell_counter][f] =
                        local_dof_indices[f * dofs_per_face];
                    }

                  const unsigned int start_cell_dofs = 2 * dim * dofs_per_face;
                  for (unsigned int i = 0; i < fe.dofs_per_cell - start_cell_dofs; ++i)
                    AssertThrow(local_dof_indices[start_cell_dofs + i] ==
                                  local_dof_indices[start_cell_dofs] + i,
                                ExcInternalError());

                  dof_indices_per_entity[cell_counter][2 * dim] =
                    local_dof_indices[start_cell_dofs];

                  ++cell_counter;
                }
            }

          IndexSet ghost_index_set(locally_owned_dofs.size());
          ghost_index_set.add_indices(ghost_indices.begin(), ghost_indices.end());
          ghost_index_set.compress();
          Utilities::MPI::Partitioner partitioner_dofs(locally_owned_dofs, ghost_index_set, comm);

          std::vector<types::global_dof_index> tmp_array(partitioner_dofs.n_import_indices());
          std::vector<types::global_dof_index> numbers_ghosts(partitioner_dofs.n_ghost_indices());
          std::vector<MPI_Request>             requests;
          partitioner_dofs.export_to_ghosted_array_start(3,
                                                         make_const_array_view(dof_numbers),
                                                         make_array_view(tmp_array),
                                                         make_array_view(numbers_ghosts),
                                                         requests);
          partitioner_dofs.export_to_ghosted_array_finish(make_array_view(numbers_ghosts),
                                                          requests);

          IndexSet owned_dofs(positions.second);
          owned_dofs.add_range(positions.first, positions.first + n_unconstrained_owned_dofs);
          std::vector<types::global_dof_index> compressed_ghost;
          compressed_ghost.reserve(numbers_ghosts.size());
          for (const types::global_dof_index a : numbers_ghosts)
            if (a != numbers::invalid_dof_index)
              compressed_ghost.push_back(a);
          IndexSet ghost_dofs(positions.second);
          ghost_dofs.add_indices(compressed_ghost.begin(), compressed_ghost.end());
          ghost_dofs.compress();

          partitioner = std::make_shared<Utilities::MPI::Partitioner>(owned_dofs, ghost_dofs, comm);


          dof_indices = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("dof_indices", Kokkos::WithoutInitializing), 2 * dim + 1, n_cells);

          neighbor_cells = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("neighbor_cells", Kokkos::WithoutInitializing), 2 * dim, n_cells);

          auto dof_indices_host = Kokkos::create_mirror_view(dof_indices);

          auto neighbor_cells_host = Kokkos::create_mirror_view(neighbor_cells);

          dof_indices_per_cell = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("dof_indices_per_cell", Kokkos::WithoutInitializing),
            fe.dofs_per_cell,
            n_cells);

          auto dof_indices_per_cell_host = Kokkos::create_mirror_view(dof_indices_per_cell);

          {
            for (unsigned int cell_id = 0; cell_id < n_cells; ++cell_id)
              {
                for (unsigned int i = 0; i < 2 * dim; ++i)
                  {
                    neighbor_cells_host(i, cell_id) = numbers::invalid_unsigned_int;
                    dof_indices_host(i, cell_id)    = numbers::invalid_unsigned_int;
                  }

                for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                  dof_indices_per_cell_host(i, cell_id) = numbers::invalid_unsigned_int;

                dof_indices_host(2 * dim, cell_id) = numbers::invalid_unsigned_int;
              }
          }

          std::array<std::vector<unsigned int>, 2 * dim> cells_at_dirichlet_boundary_by_face;
          std::vector<unsigned int> cell_indices(dof_handler.get_triangulation().n_active_cells(),
                                                 numbers::invalid_unsigned_int);

          cell_counter = 0;
          for (const auto &cell : dof_handler.active_cell_iterators())
            {
              if (cell->is_locally_owned())
                {
                  for (unsigned int f = 0; f < 2 * dim + 1; ++f)
                    {
                      const types::global_dof_index index = dof_indices_per_entity[cell_counter][f];
                      const unsigned int      my_index    = partitioner_dofs.global_to_local(index);
                      types::global_dof_index number_compressed;

                      if (my_index < locally_owned_dofs.n_elements())
                        number_compressed = dof_numbers[my_index];
                      else
                        number_compressed = numbers_ghosts[my_index - dof_numbers.size()];

                      Assert(number_compressed != numbers::invalid_dof_index ||
                               constraints.is_constrained(index),
                             ExcInternalError());

                      if (number_compressed != numbers::invalid_dof_index)
                        dof_indices_host(f, cell_counter) =
                          partitioner->global_to_local(number_compressed);
                      else
                        dof_indices_host(f, cell_counter) = numbers::invalid_unsigned_int;
                    }

                  cell_indices[cell->active_cell_index()] = cell_counter;


                  for (unsigned int f = 0; f < 2 * dim; ++f)
                    if (dof_indices_host(f, cell_counter) == numbers::invalid_unsigned_int)
                      cells_at_dirichlet_boundary_by_face[f].push_back(cell_counter);


                  cell->get_dof_indices(local_dof_indices);

                  // Adjust dof indices due to periodicity
                  for (types::global_dof_index &a : local_dof_indices)
                    {
                      const auto line = constraints.get_constraint_entries(a);
                      if (line != nullptr && line->size() == 1 && (*line)[0].second == Number(1.0))
                        a = (*line)[0].first;
                    }

                  if (partitioner)
                    for (auto &index : local_dof_indices)
                      index = partitioner->global_to_local(index);

                  for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                    {
                      const types::global_dof_index dof_index =
                        local_dof_indices[lexicographic_numbering[i]];

                      if (constraints.is_constrained(dof_index))
                        dof_indices_per_cell_host(i, cell_counter) = numbers::invalid_unsigned_int;
                      else
                        dof_indices_per_cell_host(i, cell_counter) = dof_index;
                    }

                  ++cell_counter;
                }
            }

          // put cells at Dirichlet boundary together in one data structure
          unsigned int n_cells_at_dirichlet_boundary = 0;
          for (unsigned int f = 0; f < 2 * dim; ++f)
            n_cells_at_dirichlet_boundary += cells_at_dirichlet_boundary_by_face[f].size();

          std::map<unsigned int, std::vector<std::array<types::global_dof_index, 5>>>
            proc_neighbors;

          cell_counter = 0;

          for (const auto &cell : dof_handler.active_cell_iterators())
            {
              if (cell->is_locally_owned())
                {
                  for (unsigned int f = 0; f < 2 * dim; ++f)
                    {
                      const bool at_boundary = cell->at_boundary(f);
                      const bool has_periodic_neighbor =
                        at_boundary && cell->has_periodic_neighbor(f);

                      if (at_boundary == false || has_periodic_neighbor)
                        {
                          const auto neighbor =
                            has_periodic_neighbor ? cell->periodic_neighbor(f) : cell->neighbor(f);

                          if (neighbor->is_locally_owned())
                            {
                              AssertIndexRange(neighbor->active_cell_index(), cell_indices.size());
                              neighbor_cells_host(f, cell_counter) =
                                cell_indices[neighbor->active_cell_index()];
                            }
                          else
                            {
                              std::array<types::global_dof_index, 5> neighbor_data;
                              neighbor_data[0] = cell_counter;
                              neighbor_data[1] = has_periodic_neighbor ?
                                                   cell->periodic_neighbor_face_no(f) :
                                                   cell->neighbor_face_no(f);
                              neighbor_data[2] = cell->global_active_cell_index();
                              neighbor_data[3] = neighbor->global_active_cell_index();
                              neighbor_data[4] = f;
                              proc_neighbors[neighbor->subdomain_id()].push_back(neighbor_data);
                              // set dummy
                              neighbor_cells_host(f, cell_counter) =
                                cell_indices[cell->active_cell_index()];
                            }
                        }
                    }

                  ++cell_counter;
                }
            }
          Kokkos::deep_copy(dof_indices, dof_indices_host);
          Kokkos::fence();

          Kokkos::deep_copy(neighbor_cells, neighbor_cells_host);
          Kokkos::fence();

          Kokkos::deep_copy(dof_indices_per_cell, dof_indices_per_cell_host);
          Kokkos::fence();

          {
            std::vector<Polynomials::Polynomial<double>> basis =
              Polynomials::generate_complete_Lagrange_basis(quadrature.get_points());


            interpolate_quad_to_boundary =
              Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
                Kokkos::view_alloc("interpolate_quad_to_boundary", Kokkos::WithoutInitializing),
                2,
                basis.size(),
                2);
            auto interpolate_quad_to_boundary_host =
              Kokkos::create_mirror_view(interpolate_quad_to_boundary);

            std::vector<double> val_and_der(2);

            for (unsigned int i = 0; i < basis.size(); ++i)
              {
                basis[i].value(0., val_and_der);
                interpolate_quad_to_boundary_host(0, i, 0) = val_and_der[0];
                interpolate_quad_to_boundary_host(1, i, 0) = val_and_der[1];

                basis[i].value(1., val_and_der);
                interpolate_quad_to_boundary_host(0, i, 1) = val_and_der[0];
                interpolate_quad_to_boundary_host(1, i, 1) = val_and_der[1];
              }

            Kokkos::deep_copy(interpolate_quad_to_boundary, interpolate_quad_to_boundary_host);
            Kokkos::fence();

            // std::cout << basis.size() << " == " << fe.degree << std::endl;
            // for (unsigned int i = 0; i < 2; ++i)
            //   for (unsigned int j = 0; j < basis.size(); ++j)
            //     for (int k = 0; k < 2; ++k)
            //       std::cout << interpolate_quad_to_boundary_host(i, j, k) << "  ";
            // std::cout << std::endl;
          }
        }

        compute_geometric_tensors(mapping, quadrature, dof_handler, n_cells);
        compute_face_info(mapping, dof_handler, quadrature);

        // Kokkos::Array<DeviceVector<Number>, 2> shape_values;
        shape_values[0] = shape_info[0].shape_values;
        shape_values[1] = shape_info[1].shape_values;
      }

      // Face lists and the geometry of the face integrals: J^{-1} n, JxW,
      // penalty, Piola matrix. Affine cells, standard orientation, one MPI
      // rank.
      void
      compute_face_info(const Mapping<dim>    &mapping,
                        const DoFHandler<dim> &dof_handler,
                        const Quadrature<1>   &quadrature)
      {
        AssertThrow(Utilities::MPI::n_mpi_processes(dof_handler.get_mpi_communicator()) == 1,
                    ExcNotImplemented());

        const unsigned int n_q_face = Utilities::pow(quadrature.size(), dim - 1);
        const unsigned int n_q_1d   = quadrature.size();

        constexpr int symmetric_tensor_dim = (dim * (dim + 1)) / 2;

        face_values_at_quads = Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("face_values_at_quads", Kokkos::WithoutInitializing),
          n_q_face,
          2 * dim,
          std::size_t(dim) * n_cells);
        face_speed_values_at_quads = Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("face_speed_values_at_quads", Kokkos::WithoutInitializing),
          n_q_face,
          2 * dim,
          std::size_t(dim) * n_cells);
        face_normal_derivatives_at_quads =
          Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("face_normal_derivatives_at_quads", Kokkos::WithoutInitializing),
            n_q_face,
            2 * dim,
            std::size_t(dim) * n_cells);

        std::vector<typename DoFHandler<dim>::active_cell_iterator> local_cells;
        std::vector<unsigned int> active_to_local(dof_handler.get_triangulation().n_active_cells(),
                                                  numbers::invalid_unsigned_int);
        for (const auto &cell : dof_handler.active_cell_iterators())
          if (cell->is_locally_owned())
            {
              active_to_local[cell->active_cell_index()] = local_cells.size();
              local_cells.push_back(cell);
            }

        face_info_cpu[0].clear();
        face_info_cpu[1].clear();
        for (unsigned int c = 0; c < n_cells; ++c)
          for (const unsigned int f : local_cells[c]->face_indices())
            if (local_cells[c]->at_boundary(f))
              face_info_cpu[1].push_back(
                {{c,
                  numbers::invalid_unsigned_int,
                  f,
                  static_cast<unsigned int>(local_cells[c]->face(f)->boundary_id()),
                  0u}});
            else if (f % 2 == 1)
              {
                const auto neighbor = local_cells[c]->neighbor(f);
                AssertThrow(!neighbor->has_children() &&
                              local_cells[c]->neighbor_face_no(f) == f - 1,
                            ExcNotImplemented());
                face_info_cpu[0].push_back(
                  {{c, active_to_local[neighbor->active_cell_index()], f, f - 1, 0u}});
              }

        const std::string names[] = {"inner_face_info", "boundary_face_info"};
        for (unsigned int i = 0; i < 2; ++i)
          {
            face_info[i] = Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space>(
              Kokkos::view_alloc(names[i], Kokkos::WithoutInitializing), face_info_cpu[i].size());
            auto host = Kokkos::create_mirror_view(face_info[i]);
            for (unsigned int f = 0; f < face_info_cpu[i].size(); ++f)
              for (unsigned int k = 0; k < 5; ++k)
                host(f, k) = face_info_cpu[i][f][k];
            Kokkos::deep_copy(face_info[i], host);
          }

        const std::size_t n_inner    = face_info_cpu[0].size();
        const std::size_t n_boundary = face_info_cpu[1].size();

        jacobians_times_normal_inner_face =
          Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("jacobians_times_normal_inner_face", Kokkos::WithoutInitializing),
            n_inner * dim * n_q_face);
        jxw_inner_face = Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("jxw_inner_face", Kokkos::WithoutInitializing), n_inner * n_q_face);
        penalty_parameters_inner_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("penalty_parameters_inner_face", Kokkos::WithoutInitializing),
          n_inner);
        normal_inner_face =
          Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("normal_inner_face", Kokkos::WithoutInitializing),
            n_inner * dim * n_q_face);
        piola_inner_face = Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("piola_inner_face", Kokkos::WithoutInitializing),
            n_inner * dim * dim * n_q_face);
        jacobians_gradient_inner_face =  Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("jacobians_gradient_inner_face", Kokkos::WithoutInitializing),
            n_inner * dim * symmetric_tensor_dim * n_q_face);
        inverse_jacobians_transpose_inner_face = Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("inverse_jacobians_transpose_inner_face", Kokkos::WithoutInitializing),
            n_inner * dim * dim * n_q_face);
        inverse_jacobian_determinant_inner_face = Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("inverse_jacobian_determinant_inner_face", Kokkos::WithoutInitializing),
            n_inner * n_q_face);
            
        jacobians_times_normal_boundary_face =
          Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("jacobians_times_normal_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * dim * n_q_face);
        jxw_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("jxw_boundary_face", Kokkos::WithoutInitializing),
          n_boundary * n_q_face);
        penalty_parameters_boundary_face =
          Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("penalty_parameters_boundary_face", Kokkos::WithoutInitializing),
            n_boundary);
        normal_boundary_face =
          Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("normal_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * dim * n_q_face);
        piola_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("piola_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * dim * dim * n_q_face);
        jacobians_gradient_boundary_face =  Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("jacobians_gradient_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * dim * symmetric_tensor_dim * n_q_face);
        inverse_jacobians_transpose_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("inverse_jacobians_transpose_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * dim * dim * n_q_face);
        inverse_jacobian_determinant_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc("inverse_jacobian_determinant_boundary_face", Kokkos::WithoutInitializing),
            n_boundary * n_q_face);
            

        auto jtn_inner_host                                 = Kokkos::create_mirror_view(jacobians_times_normal_inner_face);
        auto jxw_inner_host                                 = Kokkos::create_mirror_view(jxw_inner_face);
        auto pen_inner_host                                 = Kokkos::create_mirror_view(penalty_parameters_inner_face);
        auto n_inner_host                                   = Kokkos::create_mirror_view(normal_inner_face);
        auto inverse_jacobian_determinant_inner_face_host   = Kokkos::create_mirror_view(inverse_jacobian_determinant_inner_face);
        auto piola_inner_face_host                          = Kokkos::create_mirror_view(piola_inner_face);
        auto inverse_jacobians_transpose_inner_face_host    = Kokkos::create_mirror_view(inverse_jacobians_transpose_inner_face);
        auto jacobians_gradient_inner_face_host             = Kokkos::create_mirror_view(jacobians_gradient_inner_face);
        auto jtn_bdry_host                                  = Kokkos::create_mirror_view(jacobians_times_normal_boundary_face);
        auto jxw_bdry_host                                  = Kokkos::create_mirror_view(jxw_boundary_face);
        auto pen_bdry_host                                  = Kokkos::create_mirror_view(penalty_parameters_boundary_face);
        auto n_bdry_host                                    = Kokkos::create_mirror_view(normal_boundary_face);
        auto inverse_jacobian_determinant_bdry_face_host    = Kokkos::create_mirror_view(inverse_jacobian_determinant_boundary_face);
        auto piola_bdry_face_host                           = Kokkos::create_mirror_view(piola_boundary_face);
        auto inverse_jacobians_transpose_bdry_face_host = Kokkos::create_mirror_view(inverse_jacobians_transpose_boundary_face);
        auto jacobians_gradient_bdry_face_host          = Kokkos::create_mirror_view(jacobians_gradient_boundary_face);
        

        const unsigned int degree        = dof_handler.get_fe().degree;
        const double       degree_factor = std::max(degree, 1u) * (degree + 1.);

        const Quadrature<dim - 1> face_quadrature(quadrature);
        const UpdateFlags flags = update_jacobians | update_normal_vectors | update_jacobian_grads |
        update_inverse_jacobians | update_JxW_values;
        FEFaceValues<dim> fe_face_values(mapping, dof_handler.get_fe(), face_quadrature, flags);
        FEFaceValues<dim> fe_face_values_neighbor(mapping,
                                                  dof_handler.get_fe(),
                                                  face_quadrature,
                                                  flags);

        // J^{-1} n with the normal of the first side
        const auto inverse_jacobian_times_normal =
          [](const FEFaceValues<dim> &fe_face_values, const Tensor<1, dim> &normal, unsigned int q)
        { return Tensor<2, dim>(invert(Tensor<2, dim>(fe_face_values.jacobian(q)))) * normal; };

        for (std::size_t f = 0; f < n_inner; ++f)
          {
            const auto &info = face_info_cpu[0][f];
            fe_face_values.reinit(local_cells[info[0]], info[2]);
            fe_face_values_neighbor.reinit(local_cells[info[1]], info[3]);

            for (unsigned int q = 0; q < n_q_face; ++q)
              {
                const unsigned int qd = (dim == 3 && info[2] / 2 == 1) ? 
                  q / n_q_1d + n_q_1d * (q % n_q_1d) : q;
                const Tensor<1, dim> normal = fe_face_values.normal_vector(qd);
                const Tensor<1, dim> m_minus =
                  inverse_jacobian_times_normal(fe_face_values, normal, qd);
                const Tensor<1, dim> m_plus =
                  inverse_jacobian_times_normal(fe_face_values_neighbor, normal, qd);

                const auto jacobian = fe_face_values.jacobian(qd);
                const auto det = jacobian.determinant();
                const auto jacobian_plus = fe_face_values_neighbor.jacobian(qd);
                const auto det_plus = jacobian_plus.determinant();


                const DerivativeForm<2, dim, dim> jacobian_gradient = fe_face_values.jacobian_grad(qd);
                const DerivativeForm<1, dim, dim> inv_jacobian_transpose = transpose(fe_face_values.inverse_jacobian(qd));
                const DerivativeForm<2, dim, dim> jacobian_gradient_plus = fe_face_values_neighbor.jacobian_grad(qd);
                const DerivativeForm<1, dim, dim> inv_jacobian_transpose_plus = transpose(fe_face_values_neighbor.inverse_jacobian(qd));

                jxw_inner_host(f * n_q_face + q, 0) = fe_face_values.JxW(qd);
                jxw_inner_host(f * n_q_face + q, 1) = fe_face_values_neighbor.JxW(qd);
                inverse_jacobian_determinant_inner_face_host(f * n_q_face + q, 0) = 1. / det;
                inverse_jacobian_determinant_inner_face_host(f * n_q_face + q, 1) = 1. / det_plus;


                unsigned int index = 0;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    jtn_inner_host((f * dim + d) * n_q_face + q, 0) = m_minus[d];
                    jtn_inner_host((f * dim + d) * n_q_face + q, 1) = m_plus[d];
                    n_inner_host((f * dim + d) * n_q_face + q) = normal[d];
                    for (unsigned int d1 = 0; d1 < dim; ++d1)
                      {
                        piola_inner_face_host(((f * dim + d) * dim + d1) * n_q_face + q, 0) = jacobian[d][d1]/det;
                        piola_inner_face_host(((f * dim + d) * dim + d1) * n_q_face + q, 1) = jacobian_plus[d][d1]/det_plus;  
                        inverse_jacobians_transpose_inner_face_host(((f * dim + d) * dim + d1) * n_q_face + q, 0) = 
                          inv_jacobian_transpose[d][d1];
                        inverse_jacobians_transpose_inner_face_host(((f * dim + d) * dim + d1) * n_q_face + q, 1) = 
                          inv_jacobian_transpose_plus[d][d1];
                        for (unsigned int d2 = d1; d2 < dim; ++d2)
                          {
                            const std::size_t i = (f * dim * symmetric_tensor_dim + index) * n_q_face + q;
                            jacobians_gradient_inner_face_host(i, 0) = jacobian_gradient[d][d1][d2];
                            jacobians_gradient_inner_face_host(i, 1) = jacobian_gradient_plus[d][d1][d2];
                            ++index;
                          }
                      }
                  }
                if (q == 0)
                  pen_inner_host(f) = (m_minus.norm() + m_plus.norm()) * degree_factor;
              }
          }

        for (std::size_t f = 0; f < n_boundary; ++f)
          {
            const auto &info = face_info_cpu[1][f];
            fe_face_values.reinit(local_cells[info[0]], info[2]);

            for (unsigned int q = 0; q < n_q_face; ++q)
              {
                const unsigned int qd = (dim == 3 && info[2] / 2 == 1) ? 
                  q / n_q_1d + n_q_1d * (q % n_q_1d) : q;
                const Tensor<1, dim> normal = fe_face_values.normal_vector(qd);
                const Tensor<1, dim> m =
                  inverse_jacobian_times_normal(fe_face_values, normal, qd);
                
                const auto jacobian = fe_face_values.jacobian(qd);
                const auto det = jacobian.determinant();

                const DerivativeForm<2, dim, dim> jacobian_gradient = fe_face_values.jacobian_grad(qd);
                const DerivativeForm<1, dim, dim> inv_jacobian_transpose = transpose(fe_face_values.inverse_jacobian(qd));

                jxw_bdry_host(f * n_q_face + q) = fe_face_values.JxW(qd);
                inverse_jacobian_determinant_bdry_face_host(f * n_q_face + q) = 1. / det;
                unsigned int index = 0;
                for (unsigned int d = 0; d < dim; ++d)
                {
                  jtn_bdry_host((f * dim + d) * n_q_face + q) = m[d];
                  n_bdry_host((f * dim + d) * n_q_face + q) = normal[d];
                  for (unsigned int d1 = 0; d1 < dim; ++d1)
                    {
                      piola_bdry_face_host(((f * dim + d) * dim + d1) * n_q_face + q) = jacobian[d][d1]/det;
                      inverse_jacobians_transpose_bdry_face_host(((f * dim + d) * dim + d1) * n_q_face + q) = 
                          inv_jacobian_transpose[d][d1];
                      for (unsigned int d2 = d1; d2 < dim; ++d2)
                      {
                        jacobians_gradient_bdry_face_host((f * dim * symmetric_tensor_dim + index) * n_q_face + q) =
                          jacobian_gradient[d][d1][d2];
                        ++index;
                      }
                    }
                }
                if (q == 0)
                  pen_bdry_host(f) = 2. * m.norm() * degree_factor;
              }
          }

        Kokkos::deep_copy(jacobians_times_normal_inner_face, jtn_inner_host);
        Kokkos::deep_copy(jxw_inner_face, jxw_inner_host);
        Kokkos::deep_copy(penalty_parameters_inner_face, pen_inner_host);
        Kokkos::deep_copy(normal_inner_face, n_inner_host);
        Kokkos::deep_copy(piola_inner_face, piola_inner_face_host);
        Kokkos::deep_copy(jacobians_times_normal_boundary_face, jtn_bdry_host);
        Kokkos::deep_copy(jxw_boundary_face, jxw_bdry_host);
        Kokkos::deep_copy(penalty_parameters_boundary_face, pen_bdry_host);
        Kokkos::deep_copy(normal_boundary_face, n_bdry_host);
        Kokkos::deep_copy(piola_boundary_face, piola_bdry_face_host);
        Kokkos::deep_copy(inverse_jacobian_determinant_inner_face, inverse_jacobian_determinant_inner_face_host);
        Kokkos::deep_copy(inverse_jacobian_determinant_boundary_face, inverse_jacobian_determinant_bdry_face_host);
        Kokkos::deep_copy(inverse_jacobians_transpose_inner_face, inverse_jacobians_transpose_inner_face_host);
        Kokkos::deep_copy(jacobians_gradient_inner_face, jacobians_gradient_inner_face_host);
        Kokkos::deep_copy(inverse_jacobians_transpose_boundary_face, inverse_jacobians_transpose_bdry_face_host);
        Kokkos::deep_copy(jacobians_gradient_boundary_face, jacobians_gradient_bdry_face_host);
        
        cell_piola =
          DeviceVector<Number>(Kokkos::view_alloc("cell_piola", Kokkos::WithoutInitializing),
                               std::size_t(n_cells) * dim * dim);
        auto          cell_piola_host = Kokkos::create_mirror_view(cell_piola);
        FEValues<dim> fe_values(mapping,
                                dof_handler.get_fe(),
                                Quadrature<dim>(quadrature),
                                update_jacobians);
        for (unsigned int c = 0; c < n_cells; ++c)
          {
            fe_values.reinit(local_cells[c]);
            const Tensor<2, dim> jacobian(fe_values.jacobian(0));
            const double         det = determinant(jacobian);
            for (unsigned int i = 0; i < dim; ++i)
              for (unsigned int j = 0; j < dim; ++j)
                cell_piola_host((std::size_t(c) * dim + i) * dim + j) = jacobian[i][j] / det;
          }
        Kokkos::deep_copy(cell_piola, cell_piola_host);
        Kokkos::fence();
      }

      void
      compute_geometric_tensors(const Mapping<dim>    &mapping,
                                const Quadrature<1>   &quadrature_1d,
                                const DoFHandler<dim> &dof_handler,
                                const unsigned int     n_cells)
      {
        const unsigned int n_q_points_1d = quadrature_1d.size();
        const unsigned int n_q_points    = Utilities::pow(n_q_points_1d, dim);

        constexpr int symmetric_tensor_dim = (dim * (dim + 1)) / 2;

        geometric_tensor_mass =
          DeviceVector<Number>(Kokkos::view_alloc("geometric_tensor_mass",
                                                  Kokkos::WithoutInitializing),
                               n_cells * symmetric_tensor_dim * n_q_points);

        geometric_tensor_stiffness =
          DeviceVector<Number>(Kokkos::view_alloc("geometric_tensor_stiffness",
                                                  Kokkos::WithoutInitializing),
                               n_cells * symmetric_tensor_dim * n_q_points);
        
        cell_jacobians_gradient =
          DeviceVector<Number>(Kokkos::view_alloc("cell_jacobians_gradient",
                                                  Kokkos::WithoutInitializing),
                               n_cells * dim * symmetric_tensor_dim * n_q_points);
        
        cell_inverse_jacobian_determinant =
          DeviceVector<Number>(Kokkos::view_alloc("inverse_determinants", 
                                                  Kokkos::WithoutInitializing),
                               n_cells * n_q_points);
        
        quadrature_weights = 
          DeviceVector<Number>(Kokkos::view_alloc("quadrature_weights", 
                                                  Kokkos::WithoutInitializing),
                               n_cells * n_q_points);
        cell_inverse_jacobians_transpose =
          DeviceVector<Number>(Kokkos::view_alloc("inverse_jacobian_transpose",
                                                  Kokkos::WithoutInitializing),
                               n_cells * dim * dim * n_q_points);

        cell_jacobians =
          DeviceVector<Number>(Kokkos::view_alloc("jacobian", Kokkos::WithoutInitializing),
                               n_cells * dim * dim * n_q_points);

        auto geometric_tensor_mass_host = Kokkos::create_mirror_view(geometric_tensor_mass);

        auto geometric_tensor_stiffness_host =
          Kokkos::create_mirror_view(geometric_tensor_stiffness);

        auto cell_jacobians_gradient_host =
          Kokkos::create_mirror_view(cell_jacobians_gradient);

        auto inverse_jacobian_determinant_host =
          Kokkos::create_mirror_view(cell_inverse_jacobian_determinant);
        
        auto quadrature_weights_host =
          Kokkos::create_mirror_view(quadrature_weights);

        auto inverse_jacobian_transpose_host =
          Kokkos::create_mirror_view(cell_inverse_jacobians_transpose);
        auto jacobian_host = Kokkos::create_mirror_view(cell_jacobians);

        // build tensor product quadrature
        Quadrature<dim> quadrature(quadrature_1d);

        const auto &quad_weights = quadrature.get_weights();

        const FiniteElement<dim> &fe = dof_handler.get_fe();

        FEValues<dim> fe_values(mapping,
                                fe,
                                quadrature,
                                update_jacobians | update_jacobian_grads |
                                  update_quadrature_points | update_inverse_jacobians);

        unsigned cell_counter = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          {
            if (cell->is_locally_owned())
              {
                fe_values.reinit(cell);

                for (unsigned int q = 0; q < n_q_points; ++q)
                  {
                    const DerivativeForm<1, dim, dim> jacobian     = fe_values.jacobian(q);
                    const DerivativeForm<1, dim, dim> inv_jacobian = fe_values.inverse_jacobian(q);
                    const DerivativeForm<2, dim, dim> jacobian_gradient = fe_values.jacobian_grad(q);

                    const DerivativeForm<1, dim, dim> inv_jacobian_transpose =
                      transpose(inv_jacobian);

                    const auto determinant = jacobian.determinant();

                    AssertThrow(determinant > 0,
                                ExcMessage("Jacobian determinant must be positive , but it is " +
                                           std::to_string(determinant) + "."));

                    // Number components[symmetric_tensor_dim];
                    // Number components_stiffness[symmetric_tensor_dim];


                    // we only need the symmetric part of the tensor, so we store it
                    // in a compressed format
                    int index = 0;

                    for (int d1 = 0; d1 < dim; ++d1)
                      {
                        for (int d2 = d1; d2 < dim; ++d2)
                          {
                            Number sum = 0, sum_stiffness = 0;
                            for (int k = 0; k < dim; ++k)
                              {
                                sum += jacobian[k][d1] * jacobian[k][d2];
                                sum_stiffness += inv_jacobian[d1][k] * inv_jacobian[d2][k];
                              }
                            geometric_tensor_mass_host(
                              cell_counter * symmetric_tensor_dim * n_q_points +
                              index * n_q_points + q) = sum * quad_weights[q] / determinant;

                            geometric_tensor_stiffness_host(cell_counter * symmetric_tensor_dim *
                                                              n_q_points +
                                                            index * n_q_points + q) = sum_stiffness;

                            ++index;
                          }
                        for (int d2 = 0; d2 < dim; ++d2)
                          {
                            jacobian_host(cell_counter * dim * dim * n_q_points +
                                                  (d1 * dim + d2) * n_q_points + q) =
                              jacobian[d1][d2];

                            inverse_jacobian_transpose_host(cell_counter * dim * dim *
                                                              n_q_points +
                                                            (d1 * dim + d2) * n_q_points + q) =
                              inv_jacobian_transpose[d1][d2];
                          }
                      }

                      index = 0;
                      for (int sd = 0; sd < dim; ++sd)
                      {
                        for (int d1 = 0; d1 < dim; ++d1)
                          {
                            for (int d2 = d1; d2 < dim; ++d2)
                              {
                                cell_jacobians_gradient_host(
                                  cell_counter * dim * symmetric_tensor_dim * n_q_points +
                                  index * n_q_points + q) = jacobian_gradient[sd][d1][d2];
                                ++index;
                              }
                          }
                      }
                      inverse_jacobian_determinant_host(cell_counter * n_q_points + q) = 1. / determinant;
                      quadrature_weights_host(cell_counter * n_q_points + q) = quad_weights[q];


                    // for (unsigned int c = 0; c < symmetric_tensor_dim; ++c)
                    //   {
                    //     geometric_tensor_mass_host(
                    //       cell_counter * symmetric_tensor_dim * n_q_points + c * n_q_points + q)
                    //       = components[c];
                    //     geometric_tensor_stiffness_host(
                    //       cell_counter * symmetric_tensor_dim * n_q_points + c * n_q_points + q)
                    //       = components_stiffness[c];
                    // }
                  }
                ++cell_counter;
              }
          }

        Kokkos::deep_copy(geometric_tensor_mass, geometric_tensor_mass_host);
        Kokkos::fence();
        Kokkos::deep_copy(geometric_tensor_stiffness, geometric_tensor_stiffness_host);
        Kokkos::fence();
        Kokkos::deep_copy(cell_jacobians_gradient, cell_jacobians_gradient_host);
        Kokkos::fence();
        Kokkos::deep_copy(cell_inverse_jacobian_determinant, inverse_jacobian_determinant_host);
        Kokkos::fence();
        Kokkos::deep_copy(quadrature_weights, quadrature_weights_host);
        Kokkos::fence();

        Kokkos::deep_copy(cell_inverse_jacobians_transpose, inverse_jacobian_transpose_host);
        Kokkos::fence();
        Kokkos::deep_copy(cell_jacobians, jacobian_host);
        Kokkos::fence();
      }

      void
      initialize_dof_vector(
        LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &vec) const
      {
        vec.reinit(this->partitioner);
      }
      // dst = cell operator applied to src, with compute_cell_abstracted();
      // RT degrees 1 to 4, n_q_points_1d = degree + 2
      void
      cell_operator_abstracted(VectorType       &dst,
                               const VectorType &src,
                               const VectorType &src_speed,
                               const Number      factor_mass    = Number(1),
                               const Number      factor_laplace = Number(1)) const
      {
        apply_abstracted(dst, src, src_speed, factor_mass, factor_laplace, false);
      }

      // dst = operator with the SIPG face terms of the Laplacian applied to
      // src, with the abstracted kernels
      void
      vmult_abstracted(VectorType       &dst,
                       const VectorType &src,
                       const VectorType &src_speed,
                       const Number      factor_mass    = Number(1),
                       const Number      factor_laplace = Number(1)) const
      {
        apply_abstracted(dst, src, src_speed, factor_mass, factor_laplace, true);
      }

    protected:
      void
      apply_abstracted(VectorType       &dst,
                       const VectorType &src,
                       const VectorType &src_speed,
                       const Number      factor_mass,
                       const Number      factor_laplace,
                       const bool        with_faces,
                       const Number      factor_LF=Number(1)) const
      {
        AssertThrow(quadrature->size() == shape_info[0].fe_degree + 1, ExcNotImplemented());

        constexpr bool is_serial =
          std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
        const unsigned int launch = is_serial ? 1u : numbers::invalid_unsigned_int;

        dst = Number(0);
        src.update_ghost_values();
        src_speed.update_ghost_values();
        const DeviceVector<Number> src_device(src.get_values(), src.locally_owned_size());
        const DeviceVector<Number> dst_device(dst.get_values(), dst.locally_owned_size());
        const DeviceVector<Number> src_speed_device(src_speed.get_values(), src_speed.locally_owned_size());
        const auto run = [&](const auto n_t_constant)
        {
          constexpr int n_t = decltype(n_t_constant)::value;
          constexpr int n_q = n_t + 1;

          compute_cell_abstracted<dim, n_t, n_q, Number>(shape_values[0],
                                                         shape_values[1],
                                                         shape_info[0].shape_gradients_collocation,
                                                         geometric_tensor_mass,
                                                         geometric_tensor_stiffness,
                                                         cell_jacobians,
                                                         cell_inverse_jacobians_transpose,
                                                         cell_jacobians_gradient,
                                                         cell_inverse_jacobian_determinant,
                                                         quadrature_weights,
                                                         src_device,
                                                         src_speed_device,
                                                         dst_device,
                                                         dof_indices_per_cell,
                                                         interpolate_quad_to_boundary,
                                                         face_values_at_quads,
                                                         face_speed_values_at_quads,
                                                         face_normal_derivatives_at_quads,
                                                         with_faces,
                                                         n_cells,
                                                         factor_mass,
                                                         factor_laplace,
                                                         launch,
                                                         launch,
                                                         launch);
          if (!with_faces)
            return;

          compute_faces_abstracted<dim, n_q, Number, 2>("rt_compute_inner_faces_abstracted",
                                                        shape_info[0].shape_gradients_collocation,
                                                        //cell_piola,
                                                        piola_inner_face,
                                                        inverse_jacobian_determinant_inner_face,
                                                        jacobians_times_normal_inner_face,
                                                        jxw_inner_face,
                                                        jacobians_gradient_inner_face,
                                                        inverse_jacobians_transpose_inner_face,
                                                        normal_inner_face,
                                                        penalty_parameters_inner_face,
                                                        face_values_at_quads,
                                                        face_speed_values_at_quads,
                                                        face_normal_derivatives_at_quads,
                                                        face_info[0],
                                                        face_info_cpu[0].size(),
                                                        n_cells,
                                                        factor_laplace,
                                                        factor_LF,
                                                        launch,
                                                        launch,
                                                        launch);
          compute_faces_abstracted<dim, n_q, Number, 1>("rt_compute_boundary_faces_abstracted",
                                                        shape_info[0].shape_gradients_collocation,
                                                        //cell_piola,
                                                        piola_boundary_face,
                                                        inverse_jacobian_determinant_boundary_face,
                                                        jacobians_times_normal_boundary_face,
                                                        jxw_boundary_face,
                                                        jacobians_gradient_boundary_face,
                                                        inverse_jacobians_transpose_boundary_face,
                                                        normal_boundary_face,
                                                        penalty_parameters_boundary_face,
                                                        face_values_at_quads,
                                                        face_speed_values_at_quads,
                                                        face_normal_derivatives_at_quads,
                                                        face_info[1],
                                                        face_info_cpu[1].size(),
                                                        n_cells,
                                                        factor_laplace,
                                                        factor_LF,
                                                        launch,
                                                        launch,
                                                        launch);
          distribute_face_to_global_abstracted<dim, n_t, n_q, Number>(
            shape_values[0],
            shape_values[1],
            dst_device,
            interpolate_quad_to_boundary,
            face_values_at_quads,
            face_normal_derivatives_at_quads,
            dof_indices_per_cell,
            n_cells,
            launch,
            launch,
            launch);
        };

        switch (shape_info[0].fe_degree)
          {
            case 2:
              run(std::integral_constant<int, 2>());
              break;
            case 3:
              run(std::integral_constant<int, 3>());
              break;
            case 4:
              run(std::integral_constant<int, 4>());
              break;
            case 5:
              run(std::integral_constant<int, 5>());
              break;
            default:
              AssertThrow(false, ExcNotImplemented());
          }

        dst.compress(VectorOperation::add);
        src.zero_out_ghost_values();
        src_speed.zero_out_ghost_values();
      }

      enum class CellOperation
      {
        helmholtz,
        convective,
        convective_and_divergence
      };

      ObserverPointer<const Mapping<dim>>    mapping;
      ObserverPointer<const DoFHandler<dim>> dof_handler;

      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> dof_indices;

      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> dof_indices_per_cell;

      // used as a boundary mask to distinguish which faces are on the boundary and which are not
      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> neighbor_cells;

      std::shared_ptr<const Utilities::MPI::Partitioner>           partitioner;

      mutable std::array<double, 15> timings;

      dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> shape_info_cpu;

      Kokkos::Array<internal::MatrixFreeFunctions::UnivariateShapeData<Number>, 2> shape_info;

      ObserverPointer<const Quadrature<1>> quadrature;

      DeviceVector<Number> geometric_tensor_mass;
      DeviceVector<Number> geometric_tensor_stiffness;
      DeviceVector<Number> cell_jacobians_gradient;
      

      DeviceVector<Number> cell_inverse_jacobians_transpose;
      DeviceVector<Number> cell_jacobians;
      DeviceVector<Number> cell_inverse_jacobian_determinant;
      DeviceVector<Number> quadrature_weights;

      // std::array<std::vector<std::array<Number, 2>>, 2> interpolate_quad_to_boundary;

      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> interpolate_quad_to_boundary;

      Kokkos::Array<DeviceVector<Number>, 2> shape_values;

      // value and reference normal derivative of component c of cell
      // `cell` at face point m of local face f: (m, f, c * n_cells + cell)
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads;
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_speed_values_at_quads;
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads;

      // [0] inner faces {cell-, cell+, face-, face+, 0},
      // [1] boundary faces {cell, -, face, boundary id, 0}
      std::array<std::vector<std::array<unsigned int, 5>>, 2> face_info_cpu;
      std::array<Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space>, 2> face_info;

      // J^{-1} n at [(face * dim + d) * n_q_face + q], JxW at [face * n_q_face + q]
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>
        jacobians_times_normal_inner_face;
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jxw_inner_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_parameters_inner_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>
        normal_inner_face;
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>
        piola_inner_face;
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> 
        jacobians_gradient_inner_face;
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> 
        inverse_jacobians_transpose_inner_face;
      Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> 
        inverse_jacobian_determinant_inner_face;

      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>
        jacobians_times_normal_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> jxw_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> penalty_parameters_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>
        normal_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>
        piola_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> 
        jacobians_gradient_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> 
        inverse_jacobians_transpose_boundary_face;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> 
        inverse_jacobian_determinant_boundary_face;

      // Piola matrix J / det J per cell, row-major
      DeviceVector<Number> cell_piola;


      unsigned int n_cells;
    };

  } // namespace RT

} // namespace Portable


DEAL_II_NAMESPACE_CLOSE

#endif