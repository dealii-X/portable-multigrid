#ifndef testsuite_rt_operator_reference_h
#define testsuite_rt_operator_reference_h

// FEValues reference of the Raviart-Thomas operator
//   factor_mass (u, v) + factor_laplace (grad u, grad v) - (u (x) w, grad v)
// with the SIPG face terms of the Laplacian and the Lax-Friedrichs flux
//   ({u (w.n)} + factor_LF / 2 max|w.n| [u], [v])
// of the convective term, w a given RT field (the speed), on a sheared
// (affine) mesh, and the test driver against
// Portable::RT::RaviartThomasOperatorBase.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <sstream>
#include <vector>

#include "deformed_mesh_util.h"
#include "operators/portable_momentum_operator_rt.h"

namespace rt_operator_test
{
  using namespace dealii;

  using HostVector = LinearAlgebra::distributed::Vector<double>;

  template <int dim>
  Point<dim>
  shear(const Point<dim> &p)
  {
    if constexpr (dim == 2)
      return Point<dim>(p[0] + 0.30 * p[1], p[1] + 0.15 * p[0]);
    else
      return Point<dim>(p[0] + 0.30 * p[1] + 0.10 * p[2],
                        p[1] + 0.15 * p[0] + 0.20 * p[2],
                        p[2] + 0.05 * p[0] + 0.25 * p[1]);
  }



  // smooth non-affine perturbation of [0, 2]^dim, applied before shear():
  // the cells become general (non-parallelogram) quadrilaterals/hexahedra
  // with MappingQ(1), so that grad J != 0
  template <int dim>
  Point<dim>
  bend(const Point<dim> &p)
  {
    Point<dim> q = p;
    for (unsigned int d = 0; d < dim; ++d)
      q[d] += 0.05 * std::sin(0.5 * numbers::PI * p[(d + 1) % dim]) * std::sin(0.5 * numbers::PI * p[d]);
      //q[d] += 0.05 * std::sin(numbers::PI * p[(d + 1) % dim]) * std::sin(0.5 * numbers::PI * p[d]);
    return q;
  }



  // non-constant convective speed, interpolated into the RT space
  template <int dim>
  class SpeedFunction : public Function<dim>
  {
  public:
    SpeedFunction()
      : Function<dim>(dim)
    {}

    double
    value(const Point<dim> &p, const unsigned int component) const override
    {
      if (component == 0)
        return 1.0 + 0.5 * std::sin(numbers::PI * p[1]) + 0.3 * p[0] * p[1];
      if (component == 1)
        return -0.7 + 0.6 * std::cos(numbers::PI * p[0]) - 0.2 * p[1] * p[1];
      return 0.4 + 0.5 * std::sin(numbers::PI * (p[0] + p[1])) * p[dim - 1];
    }
  };



  // |J^{-1} n| at face point q
  template <int dim>
  double
  inverse_jacobian_times_normal_norm(const FEFaceValuesBase<dim> &fe_face_values,
                                     const Tensor<1, dim>        &normal,
                                     const unsigned int           q)
  {
    return (Tensor<2, dim>(fe_face_values.inverse_jacobian(q)) * normal).norm();
  }



  // dst = A src; with_faces: SIPG terms of factor_laplace (grad u, grad v),
  // boundary id 0 natural, others homogeneous Dirichlet, penalty
  // (|J^{-1} n|^- + |J^{-1} n|^+) max(p, 1) (p + 1), p = fe.degree.
  // speed != nullptr: convective term -(u (x) w, grad v) on the cells and,
  // with_faces, the Lax-Friedrichs flux in the convention of the kernels:
  //   inner faces      ({u (w.n)} + factor_LF / 2 max(|w^-.n|, |w^+.n|) [u], [v])
  //   Dirichlet faces  (factor_LF |w.n| u, v)   (mirror u^+ = -u^-)
  //   natural faces    ((w.n) u, v)             (u^+ = u^-)
  template <int dim>
  void
  apply_reference(const Mapping<dim>    &mapping,
                  const DoFHandler<dim> &dof_handler,
                  const unsigned int     n_q_points_1d,
                  const double           factor_mass,
                  const double           factor_laplace,
                  const bool             with_faces,
                  const HostVector      &src,
                  const HostVector      *speed,
                  const double           factor_LF,
                  HostVector            &dst)
  {
    const FiniteElement<dim>        &fe = dof_handler.get_fe();
    const FEValuesExtractors::Vector u(0);

    const auto apply_local =
      [&](const FullMatrix<double> &matrix, const std::vector<types::global_dof_index> &dof_indices)
    {
      Vector<double> src_local(dof_indices.size()), dst_local(dof_indices.size());
      for (unsigned int i = 0; i < dof_indices.size(); ++i)
        src_local(i) = src(dof_indices[i]);
      matrix.vmult(dst_local, src_local);
      for (unsigned int i = 0; i < dof_indices.size(); ++i)
        dst(dof_indices[i]) += dst_local(i);
    };

    src.update_ghost_values();
    if (speed != nullptr)
      speed->update_ghost_values();
    dst = 0;

    {
      FEValues<dim>                        fe_values(mapping,
                              fe,
                              QGauss<dim>(n_q_points_1d),
                              update_values | update_gradients | update_JxW_values);
      FullMatrix<double>                   matrix(fe.dofs_per_cell);
      std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
      std::vector<Tensor<1, dim>>          values(fe.dofs_per_cell);
      std::vector<Tensor<2, dim>>          gradients(fe.dofs_per_cell);
      std::vector<Tensor<1, dim>>          speed_values(fe_values.n_quadrature_points);

      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            if (speed != nullptr)
              fe_values[u].get_function_values(*speed, speed_values);
            matrix = 0;
            for (const unsigned int q : fe_values.quadrature_point_indices())
              {
                const Tensor<1, dim> w = speed != nullptr ? speed_values[q] : Tensor<1, dim>();
                for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                  {
                    values[i]    = fe_values[u].value(i, q);
                    gradients[i] = fe_values[u].gradient(i, q);
                  }
                // (u (x) w) : grad v = u . (grad v w)
                for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                  {
                    const Tensor<1, dim> grad_v_w = gradients[i] * w;
                    for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
                      matrix(i, j) += (factor_mass * (values[i] * values[j]) +
                                       factor_laplace * scalar_product(gradients[i], gradients[j]) -
                                       values[j] * grad_v_w) *
                                      fe_values.JxW(q);
                  }
              }
            cell->get_dof_indices(dof_indices);
            apply_local(matrix, dof_indices);
          }
    }

    if (with_faces)
      {
        const unsigned int degree        = fe.degree;
        const double       degree_factor = std::max(degree, 1u) * (degree + 1.);
        const UpdateFlags  flags         = update_values | update_gradients | update_JxW_values |
                                  update_normal_vectors | update_inverse_jacobians;
        const QGauss<dim - 1> face_quadrature(n_q_points_1d);

        FEInterfaceValues<dim> fe_interface_values(mapping, fe, face_quadrature, flags);
        FEFaceValues<dim>      fe_face_values(mapping, fe, face_quadrature, flags);

        for (const auto &cell : dof_handler.active_cell_iterators())
          {
            if (!cell->is_locally_owned())
              continue;
            for (const unsigned int f : cell->face_indices())
              if (!cell->at_boundary(f) && f % 2 == 1)
                {
                  fe_interface_values.reinit(cell,
                                             f,
                                             numbers::invalid_unsigned_int,
                                             cell->neighbor(f),
                                             cell->neighbor_face_no(f),
                                             numbers::invalid_unsigned_int);
                  const auto          &fe_face_0 = fe_interface_values.get_fe_face_values(0);
                  const auto          &fe_face_1 = fe_interface_values.get_fe_face_values(1);
                  const Tensor<1, dim> normal_0  = fe_interface_values.normal_vector(0);

                  std::vector<Tensor<1, dim>> speed_0(face_quadrature.size()),
                    speed_1(face_quadrature.size());
                  if (speed != nullptr)
                    {
                      fe_face_0[u].get_function_values(*speed, speed_0);
                      fe_face_1[u].get_function_values(*speed, speed_1);
                    }

                  const double sigma =
                    (inverse_jacobian_times_normal_norm(fe_face_0, normal_0, 0) +
                     inverse_jacobian_times_normal_norm(fe_face_1, normal_0, 0)) *
                    degree_factor;

                  const unsigned int n_dofs = fe_interface_values.n_current_interface_dofs();
                  FullMatrix<double> matrix(n_dofs);
                  for (const unsigned int q : fe_interface_values.quadrature_point_indices())
                    {
                      const Tensor<1, dim> normal = fe_interface_values.normal_vector(q);
                      const double         wn_0   = speed_0[q] * normal;
                      const double         wn_1   = speed_1[q] * normal;
                      const double         lambda =
                        0.5 * factor_LF * std::max(std::abs(wn_0), std::abs(wn_1));
                      for (unsigned int i = 0; i < n_dofs; ++i)
                        {
                          const Tensor<1, dim> jump_i = fe_interface_values[u].jump_in_values(i, q);
                          const Tensor<1, dim> average_dn_i =
                            fe_interface_values[u].average_of_gradients(i, q) * normal;
                          for (unsigned int j = 0; j < n_dofs; ++j)
                            {
                              const Tensor<1, dim> jump_j =
                                fe_interface_values[u].jump_in_values(j, q);
                              const Tensor<1, dim> average_dn_j =
                                fe_interface_values[u].average_of_gradients(j, q) * normal;
                              // {u (w.n)}: values of trial function j on both sides
                              const Tensor<1, dim> average_uwn_j =
                                0.5 * (fe_interface_values[u].value(true, j, q) * wn_0 +
                                       fe_interface_values[u].value(false, j, q) * wn_1);
                              matrix(i, j) +=
                                (factor_laplace * (sigma * (jump_j * jump_i) -
                                                   average_dn_j * jump_i - jump_j * average_dn_i) +
                                 (average_uwn_j + lambda * jump_j) * jump_i) *
                                fe_interface_values.JxW(q);
                            }
                        }
                    }
                  apply_local(matrix, fe_interface_values.get_interface_dof_indices());
                }
              else if (cell->at_boundary(f) &&
                       (cell->face(f)->boundary_id() != 0 || speed != nullptr))
                {
                  const bool dirichlet = cell->face(f)->boundary_id() != 0;
                  fe_face_values.reinit(cell, f);
                  std::vector<Tensor<1, dim>> speed_values(face_quadrature.size());
                  if (speed != nullptr)
                    fe_face_values[u].get_function_values(*speed, speed_values);
                  const double sigma =
                    2. *
                    inverse_jacobian_times_normal_norm(fe_face_values,
                                                       fe_face_values.normal_vector(0),
                                                       0) *
                    degree_factor;

                  FullMatrix<double> matrix(fe.dofs_per_cell);
                  for (const unsigned int q : fe_face_values.quadrature_point_indices())
                    {
                      const Tensor<1, dim> normal = fe_face_values.normal_vector(q);
                      const double         wn     = speed_values[q] * normal;
                      // convective flux times u.v: mirror (Dirichlet) or outflow (natural)
                      const double convection = dirichlet ? factor_LF * std::abs(wn) : wn;
                      for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                        {
                          const Tensor<1, dim> v_i  = fe_face_values[u].value(i, q);
                          const Tensor<1, dim> dn_i = fe_face_values[u].gradient(i, q) * normal;
                          for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
                            {
                              const Tensor<1, dim> v_j  = fe_face_values[u].value(j, q);
                              const Tensor<1, dim> dn_j = fe_face_values[u].gradient(j, q) * normal;
                              const double sipg =
                                dirichlet ?
                                  factor_laplace *
                                    (2. * sigma * (v_j * v_i) - dn_j * v_i - v_j * dn_i) :
                                  0.;
                              matrix(i, j) +=
                                (sipg + convection * (v_j * v_i)) * fe_face_values.JxW(q);
                            }
                        }
                    }
                  std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
                  cell->get_dof_indices(dof_indices);
                  apply_local(matrix, dof_indices);
                }
          }
      }

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();
  }



  // Portable operator against apply_reference() for a few coefficient
  // pairs; with_convection: speed = SpeedFunction interpolated into the RT
  // space, otherwise zero (no convective terms); non_affine: bend() before
  // shear(), general cells
  template <int dim>
  void
  test(const unsigned int                            degree,
       const bool                                    with_faces,
       const std::vector<std::pair<double, double>> &factors,
       const bool                                    with_convection = false,
       const bool                                    non_affine      = false)
  {
    deallog << "dim = " << dim << ", degree = " << degree << std::endl;

    parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
    GridGenerator::hyper_cube(tria, 0., 2.);
    tria.refine_global(dim == 2 ? 3 : 1);
    if (non_affine)
      GridTools::transform(&bend<dim>, tria);
    GridTools::transform(&shear<dim>, tria);

    // homogeneous Dirichlet on the faces at x = 0, natural elsewhere
    for (const auto &cell : tria.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->at_boundary(f) && f == 0)
          cell->face(f)->set_boundary_id(1);

    const FE_RaviartThomasNodal<dim> fe(degree);
    DoFHandler<dim>                  dof_handler(tria);
    dof_handler.distribute_dofs(fe);
    deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;

    const MappingQ<dim> mapping(1);
    const QGauss<1>     quadrature(degree + 2);

    AffineConstraints<double> constraints;
    constraints.close();

    Portable::RT::RaviartThomasOperatorBase<dim, double> rt_operator;
    rt_operator.reinit(mapping, dof_handler, constraints, quadrature);

    const IndexSet locally_relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
    HostVector     src_host(dof_handler.locally_owned_dofs(), locally_relevant, MPI_COMM_WORLD);
    HostVector     dst_ref(src_host);
    for (const types::global_dof_index i : dof_handler.locally_owned_dofs())
      src_host(i) = std::sin(0.37 * i + 0.1);

    HostVector speed_host(src_host);
    speed_host = 0;
    if (with_convection)
      {
        HostVector speed_owned(dof_handler.locally_owned_dofs(), MPI_COMM_WORLD);
        VectorTools::interpolate(mapping, dof_handler, SpeedFunction<dim>(), speed_owned);
        for (const types::global_dof_index i : dof_handler.locally_owned_dofs())
          speed_host(i) = speed_owned(i);
      }

    deformed_mesh_test::DeviceVectorType<double> src, speed, dst, dst_ref_device;
    rt_operator.initialize_dof_vector(src);
    rt_operator.initialize_dof_vector(speed);
    rt_operator.initialize_dof_vector(dst);
    rt_operator.initialize_dof_vector(dst_ref_device);

    const auto to_device =
      [](const HostVector &host, deformed_mesh_test::DeviceVectorType<double> &device)
    {
      LinearAlgebra::ReadWriteVector<double> rw(host.locally_owned_elements());
      rw.import_elements(host, VectorOperation::insert);
      device.import_elements(rw, VectorOperation::insert);
    };
    to_device(src_host, src);
    to_device(speed_host, speed);

    for (const auto &[factor_mass, factor_laplace] : factors)
      {
        apply_reference(mapping,
                        dof_handler,
                        degree + 2,
                        factor_mass,
                        factor_laplace,
                        with_faces,
                        src_host,
                        with_convection ? &speed_host : nullptr,
                        1.,
                        dst_ref);
        to_device(dst_ref, dst_ref_device);

        if (with_faces)
          rt_operator.vmult_abstracted(dst, src, speed, factor_mass, factor_laplace);
        else
          rt_operator.cell_operator_abstracted(dst, src, speed, factor_mass, factor_laplace);

        std::ostringstream name;
        name << (with_faces ? "vmult_abstracted(" : "cell_operator_abstracted(") << factor_mass
             << ", " << factor_laplace << ")" << (with_convection ? " + convection" : "")
             << (non_affine ? ", non-affine" : "");
        deformed_mesh_test::report(name.str(),
                                   deformed_mesh_test::relative_l2_difference(dst, dst_ref_device),
                                   1e-12);
      }
  }

} // namespace rt_operator_test

#endif
