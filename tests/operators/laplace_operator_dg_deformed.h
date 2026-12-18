// Portable::LaplaceOperatorDG (SIPG, FE_DGQ) on a curved, sheared mesh, on
// the axis-aligned unit cube, or on a graded box rotated by 90 degrees with
// AdditionalData::axis_aligned_cells: vmult, vmult_abstracted, Tvmult and
// compute_diagonal() against a CPU FEValues/FEInterfaceValues assembly of the
// SIPG operator.
// Optionally every 7th DoF is constrained: the reference is then the SIPG
// operator on the unconstrained DoFs, with dst = src and diagonal 1 on the
// constrained ones. Optionally the operator is built from a double one by
// reinit(other), which is destroyed before the operator is applied. With
// axis_aligned_cells also compute_rhs() against an FEValues assembly.
// Optionally vmult() overlaps the face trace exchange with the faces between
// locally owned cells (set_overlap_in_vmult()).

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_tools.h>

#include "deformed_mesh_util.h"
#include "operators/portable_laplace_operator_dg.h"

using namespace dealii;
using namespace deformed_mesh_test;

// dst = A_SIPG src, diag_full = diag(A_SIPG)
template <int dim, typename Number>
void
reference_sipg(const Mapping<dim>             &mapping,
               const DoFHandler<dim>          &dof_handler,
               const unsigned int              fe_degree,
               const unsigned int              n_q_points_1d,
               const IndexSet                 &locally_owned_dofs,
               const IndexSet                 &locally_relevant_dofs,
               const MPI_Comm                  mpi_communicator,
               const DeviceVectorType<Number> &src_device,
               DeviceVectorType<Number>       &dst_device,
               DeviceVectorType<Number>       &diag_full_device)
{
  using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

  HostVector src_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    rw.import_elements(src_device, VectorOperation::insert);
    for (const auto i : locally_owned_dofs)
      src_host(i) = rw(i);
  }
  src_host.update_ghost_values();

  HostVector dst_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
  HostVector diag_full_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

  const FiniteElement<dim> &fe            = dof_handler.get_fe();
  const unsigned int        dofs_per_cell = fe.n_dofs_per_cell();

  const QGauss<dim>     cell_quadrature(n_q_points_1d);
  const QGauss<dim - 1> face_quadrature(n_q_points_1d);

  FEValues<dim> fe_values(mapping, fe, cell_quadrature, update_gradients | update_JxW_values);
  FEInterfaceValues<dim> fe_iv(mapping,
                               fe,
                               face_quadrature,
                               update_values | update_gradients | update_JxW_values |
                                 update_normal_vectors);
  FEFaceValues<dim>      fe_face_values(mapping,
                                   fe,
                                   face_quadrature,
                                   update_values | update_gradients | update_JxW_values |
                                     update_normal_vectors);

  const auto penalty_factor = [fe_degree](const double extent_minus, const double extent_plus)
  { return fe_degree * (fe_degree + 1.) * 0.5 * (1. / extent_minus + 1. / extent_plus); };

  // apply a local matrix to the local src values and scatter rows
  const auto apply_local =
    [&](const FullMatrix<double> &matrix, const std::vector<types::global_dof_index> &dofs)
  {
    const unsigned int n = dofs.size();
    Vector<double>     x(n), y(n);
    for (unsigned int j = 0; j < n; ++j)
      x(j) = src_host(dofs[j]);
    matrix.vmult(y, x);
    for (unsigned int i = 0; i < n; ++i)
      {
        dst_host(dofs[i]) += y(i);
        diag_full_host(dofs[i]) += matrix(i, i);
      }
  };

  FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  std::vector<Tensor<1, dim>>          grads(dofs_per_cell);
  std::vector<double>                  values(dofs_per_cell), normal_grads(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned())
        continue;

      // cell term
      fe_values.reinit(cell);
      cell_matrix = 0.;
      // shape data gathered once per point (the accessors are slow in Debug)
      for (unsigned int q = 0; q < cell_quadrature.size(); ++q)
        {
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            grads[i] = fe_values.shape_grad(i, q);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            for (unsigned int j = 0; j < dofs_per_cell; ++j)
              cell_matrix(i, j) += grads[i] * grads[j] * fe_values.JxW(q);
        }
      cell->get_dof_indices(local_dof_indices);
      apply_local(cell_matrix, local_dof_indices);

      for (const unsigned int f : cell->face_indices())
        {
          if (cell->at_boundary(f))
            {
              // Dirichlet boundary (id 0 in the kernel's convention)
              Assert(cell->face(f)->boundary_id() == 0, ExcInternalError());

              const double extent = cell->measure() / cell->face(f)->measure();
              const double sigma  = penalty_factor(extent, extent);

              fe_face_values.reinit(cell, f);
              cell_matrix = 0.;
              for (unsigned int q = 0; q < face_quadrature.size(); ++q)
                {
                  const Tensor<1, dim> &n = fe_face_values.normal_vector(q);
                  for (unsigned int i = 0; i < dofs_per_cell; ++i)
                    {
                      values[i]       = fe_face_values.shape_value(i, q);
                      normal_grads[i] = fe_face_values.shape_grad(i, q) * n;
                    }
                  for (unsigned int i = 0; i < dofs_per_cell; ++i)
                    for (unsigned int j = 0; j < dofs_per_cell; ++j)
                      {
                        const double u    = values[j];
                        const double dn_u = normal_grads[j];
                        const double v    = values[i];
                        const double dn_v = normal_grads[i];
                        cell_matrix(i, j) +=
                          ((2. * sigma * u - dn_u) * v - u * dn_v) * fe_face_values.JxW(q);
                      }
                }
              apply_local(cell_matrix, local_dof_indices);
              continue;
            }

          // interior face: assembled once, by the cell with the lower id
          // among owned cells, and by the lower subdomain id for faces
          // shared with another rank
          const auto neighbor = cell->neighbor(f);
          Assert(!neighbor->has_children() && cell->level() == neighbor->level(),
                 ExcMessage("The reference assumes a globally refined mesh."));

          if (neighbor->is_locally_owned())
            {
              if (neighbor->id() < cell->id())
                continue;
            }
          else if (neighbor->subdomain_id() < cell->subdomain_id())
            continue;

          const unsigned int nf = cell->neighbor_of_neighbor(f);

          const double extent_minus = cell->measure() / cell->face(f)->measure();
          const double extent_plus  = neighbor->measure() / neighbor->face(nf)->measure();
          const double sigma        = penalty_factor(extent_minus, extent_plus);

          fe_iv.reinit(
            cell, f, numbers::invalid_unsigned_int, neighbor, nf, numbers::invalid_unsigned_int);

          const unsigned int n_iv_dofs = fe_iv.n_current_interface_dofs();
          FullMatrix<double> face_matrix(n_iv_dofs, n_iv_dofs);
          for (unsigned int q = 0; q < face_quadrature.size(); ++q)
            {
              const Tensor<1, dim> &n = fe_iv.normal_vector(q);
              std::vector<double>   jumps(n_iv_dofs), avg_normal_grads(n_iv_dofs);
              for (unsigned int i = 0; i < n_iv_dofs; ++i)
                {
                  jumps[i]            = fe_iv.jump_in_shape_values(i, q);
                  avg_normal_grads[i] = fe_iv.average_of_shape_gradients(i, q) * n;
                }
              for (unsigned int i = 0; i < n_iv_dofs; ++i)
                for (unsigned int j = 0; j < n_iv_dofs; ++j)
                  {
                    const double jump_u   = jumps[j];
                    const double avg_dn_u = avg_normal_grads[j];
                    const double jump_v   = jumps[i];
                    const double avg_dn_v = avg_normal_grads[i];
                    face_matrix(i, j) +=
                      (sigma * jump_u * jump_v - avg_dn_u * jump_v - jump_u * avg_dn_v) *
                      fe_iv.JxW(q);
                  }
            }
          apply_local(face_matrix, fe_iv.get_interface_dof_indices());
        }
    }

  dst_host.compress(VectorOperation::add);
  diag_full_host.compress(VectorOperation::add);

  LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
  for (const auto i : locally_owned_dofs)
    rw(i) = static_cast<Number>(dst_host(i));
  dst_device.import_elements(rw, VectorOperation::insert);
  for (const auto i : locally_owned_dofs)
    rw(i) = static_cast<Number>(diag_full_host(i));
  diag_full_device.import_elements(rw, VectorOperation::insert);
}



template <int dim, int fe_degree, typename Number>
void
test(const bool overlap,
     const bool deformed,
     const bool axis_aligned_cells,
     const bool constrained,
     const bool from_double,
     const bool overlap_in_vmult)
{
  using VectorType = DeviceVectorType<Number>;
  using Operator   = Portable::LaplaceOperatorDG<dim, fe_degree, fe_degree + 1, Number>;

  const double tolerance = std::is_same_v<Number, double> ? 1e-12 : 1e-5;

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  const CurvedShearedManifold<dim>          manifold;
  if (deformed)
    make_deformed_triangulation(triangulation, manifold, dim == 2 ? 3 : 2);
  else if (axis_aligned_cells)
    {
      // graded cells of different extents per direction; the rotation
      // (x, y) -> (-y, x) maps reference x to physical y
      std::vector<std::vector<double>> step_sizes(dim);
      step_sizes[0] = {0.1, 0.3, 0.2};
      step_sizes[1] = {0.25, 0.15};
      if (dim == 3)
        step_sizes[2] = {0.2, 0.35};
      Point<dim> p2;
      for (unsigned int d = 0; d < dim; ++d)
        for (const double step : step_sizes[d])
          p2[d] += step;
      GridGenerator::subdivided_hyper_rectangle(triangulation, step_sizes, Point<dim>(), p2);
      GridTools::transform(
        [](const Point<dim> &p)
        {
          Point<dim> q = p;
          q[0]         = -p[1];
          q[1]         = p[0];
          return q;
        },
        triangulation);
      triangulation.refine_global(1);
    }
  else
    {
      GridGenerator::hyper_cube(triangulation, 0., 1.);
      triangulation.refine_global(dim == 2 ? 3 : 2);
    }

  const FE_DGQ<dim>   fe(fe_degree);
  const MappingQ<dim> mapping(fe_degree);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  // weak boundary conditions: no constraints, except for the test of them
  AffineConstraints<Number> constraints;
  constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
  if (constrained)
    for (const auto i : locally_relevant_dofs)
      if (i % 7 == 0)
        constraints.add_line(i);
  constraints.close();

  typename Operator::AdditionalData additional_data;
  additional_data.axis_aligned_cells = axis_aligned_cells;
  Operator op;
  if (from_double)
    {
      using OperatorDouble = Portable::LaplaceOperatorDG<dim, fe_degree, fe_degree + 1, double>;
      AffineConstraints<double> constraints_double;
      constraints_double.copy_from(constraints);
      typename OperatorDouble::AdditionalData data_double;
      data_double.axis_aligned_cells = axis_aligned_cells;
      const OperatorDouble op_double(
        mapping, dof_handler, constraints_double, overlap, data_double);
      op.reinit(op_double);
    }
  else
    op.reinit(mapping, dof_handler, constraints, overlap, additional_data);
  op.set_overlap_in_vmult(overlap_in_vmult);

  VectorType src, src_unconstrained, dst, dst_ref, diag_full_ref;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(src_unconstrained);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_ref);
  op.initialize_dof_vector(diag_full_ref);

  fill_source(src, locally_owned_dofs);
  fill_source(src_unconstrained, locally_owned_dofs, &constraints);

  reference_sipg<dim, Number>(mapping,
                              dof_handler,
                              fe_degree,
                              fe_degree + 1,
                              locally_owned_dofs,
                              locally_relevant_dofs,
                              MPI_COMM_WORLD,
                              src_unconstrained,
                              dst_ref,
                              diag_full_ref);

  if (constrained)
    {
      LinearAlgebra::ReadWriteVector<Number> rw_src(locally_owned_dofs), rw_dst(locally_owned_dofs),
        rw_diag(locally_owned_dofs);
      rw_src.import_elements(src, VectorOperation::insert);
      rw_dst.import_elements(dst_ref, VectorOperation::insert);
      rw_diag.import_elements(diag_full_ref, VectorOperation::insert);
      for (const auto i : locally_owned_dofs)
        if (constraints.is_constrained(i))
          {
            rw_dst(i)  = rw_src(i);
            rw_diag(i) = 1.;
          }
      dst_ref.import_elements(rw_dst, VectorOperation::insert);
      diag_full_ref.import_elements(rw_diag, VectorOperation::insert);
    }

  deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;

  dst = 0.;
  op.vmult(dst, src);
  Kokkos::fence();
  report("vmult", relative_l2_difference(dst, dst_ref), tolerance);

  dst = 0.;
  op.vmult_abstracted(dst, src);
  Kokkos::fence();
  report("vmult_abstracted", relative_l2_difference(dst, dst_ref), tolerance);

  dst = 0.;
  op.Tvmult(dst, src);
  Kokkos::fence();
  report("Tvmult", relative_l2_difference(dst, dst_ref), tolerance);

  op.compute_diagonal();
  Kokkos::fence();
  report("compute_diagonal",
         max_relative_diagonal_error(op.get_matrix_diagonal_inverse()->get_vector(),
                                     diag_full_ref,
                                     locally_owned_dofs,
                                     MPI_COMM_WORLD),
         tolerance);

  if (axis_aligned_cells)
    {
      const Number value = 2.5;
      VectorType   rhs, rhs_ref;
      op.initialize_dof_vector(rhs);
      op.initialize_dof_vector(rhs_ref);
      op.compute_rhs(rhs, value);
      reference_unit_rhs(mapping,
                         dof_handler,
                         constraints,
                         fe_degree + 1,
                         locally_owned_dofs,
                         locally_relevant_dofs,
                         MPI_COMM_WORLD,
                         rhs_ref);
      rhs_ref *= value;
      report("compute_rhs", relative_l2_difference(rhs, rhs_ref), tolerance);
    }
}



template <typename Number = double>
void
test_all(const bool overlap,
         const bool deformed,
         const bool axis_aligned_cells = false,
         const bool constrained        = false,
         const bool from_double        = false,
         const bool overlap_in_vmult   = false)
{
  test<2, 1, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
  test<2, 2, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
  test<2, 3, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
  test<3, 1, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
  test<3, 2, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
  test<3, 3, Number>(
    overlap, deformed, axis_aligned_cells, constrained, from_double, overlap_in_vmult);
}
