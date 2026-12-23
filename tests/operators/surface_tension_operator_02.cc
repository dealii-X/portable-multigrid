// Portable::SurfaceTensionOperator on triangles and tetrahedra
// (FESystem(FE_SimplexP(degree), dim), straight cells with moved vertices,
// split between the ranks), with surfactant on some boundary faces, against
// references on the host from FEFaceValues on the reference mesh:
// - S_f = int_f ||det(F) F^-T N|| dS0 per face; for degree 1 also the area
//   of the deformed face from its vertices
// - the residual r_i = sum_f gamma_f dS_f/du_i, dS_f/du_i by central
//   differences of S_f in each DoF of the face's cell, with gamma_f constant
//   and from the Wiechert kinetics with a history per face that puts the
//   faces into different regimes
// - the tangent vmult_add() against central differences of the residual in
//   a random direction
// - integrate_stress(), add_normal_load() and the history update as in
//   surface_tension_operator_01

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <random>

#include "../tests.h"

#include "operators/portable_surface_tension_operator.h"

using namespace dealii;

constexpr types::boundary_id surfactant_id = 7;

template <int dim>
class Displacement : public Function<dim>
{
public:
  Displacement()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.15 * std::sin(1. + c + 2. * p[0] - p[1] + (dim == 3 ? 0.5 * p[dim - 1] : 0.)) +
           0.05 * p[c] * p[(c + 1) % dim];
  }
};

using HostVector = LinearAlgebra::distributed::Vector<double>;

// int_f ||det(F) F^-T N|| dS0, F = I + Grad u
template <int dim>
double
deformed_area(const Mapping<dim>                                   &mapping,
              const DoFHandler<dim>                                &dof_handler,
              const HostVector                                     &u,
              const typename DoFHandler<dim>::active_cell_iterator &cell,
              const unsigned int                                    face,
              const unsigned int                                    n_q_points_1d)
{
  const FEValuesExtractors::Vector displacement(0);
  FEFaceValues<dim>                fe_face_values(mapping,
                                   dof_handler.get_fe(),
                                   QGaussSimplex<dim - 1>(n_q_points_1d),
                                   update_gradients | update_normal_vectors | update_JxW_values);
  fe_face_values.reinit(cell, face);
  std::vector<Tensor<2, dim>> grads(fe_face_values.n_quadrature_points);
  fe_face_values[displacement].get_function_gradients(u, grads);
  double area = 0.;
  for (unsigned int q = 0; q < grads.size(); ++q)
    {
      Tensor<2, dim> F = grads[q];
      for (unsigned int d = 0; d < dim; ++d)
        F[d][d] += 1.;
      area += (determinant(F) * transpose(invert(F)) * fe_face_values.normal_vector(q)).norm() *
              fe_face_values.JxW(q);
    }
  return area;
}

// the area of the straight face with the vertices moved by the displacement
template <int dim>
double
moved_face_area(const typename DoFHandler<dim>::active_cell_iterator &cell, const unsigned int face)
{
  const Displacement<dim>                                      displacement;
  std::array<Point<dim>, GeometryInfo<dim>::vertices_per_face> x;
  for (unsigned int v = 0; v < cell->face(face)->n_vertices(); ++v)
    {
      x[v] = cell->face(face)->vertex(v);
      for (unsigned int c = 0; c < dim; ++c)
        x[v][c] += displacement.value(cell->face(face)->vertex(v), c);
    }
  if constexpr (dim == 2)
    {
      return (x[1] - x[0]).norm();
    }
  else
    {
      return 0.5 * cross_product_3d(x[1] - x[0], x[2] - x[0]).norm();
    }
}

template <int dim, int degree>
void
test()
{
  deallog << "dim = " << dim << ", degree = " << degree << std::endl;
  const MPI_Comm comm = MPI_COMM_WORLD;

  // 2 x 2 (x 1) cells split into simplices, the vertices moved smoothly
  Triangulation<dim>        serial;
  std::vector<unsigned int> repetitions(dim, 2);
  repetitions[dim - 1] = (dim == 3) ? 1 : 2;
  Point<dim> upper;
  for (unsigned int d = 0; d < dim; ++d)
    upper[d] = 1.;
  GridGenerator::subdivided_hyper_rectangle_with_simplices(
    serial, repetitions, Point<dim>(), upper, true);
  for (const auto &face : serial.active_face_iterators())
    if (face->at_boundary() &&
        (face->boundary_id() == 0 || face->boundary_id() == 3 || face->boundary_id() == 5))
      face->set_boundary_id(surfactant_id);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> q = p;
      q[0] += 0.1 * std::sin(2. * p[1] + p[0]);
      q[1] += 0.1 * p[0] * p[0];
      if constexpr (dim == 3)
        {
          q[2] += 0.08 * p[0] * p[1];
        }
      return q;
    },
    serial);
  GridTools::partition_triangulation(Utilities::MPI::n_mpi_processes(comm), serial);

  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(serial, comm));

  const unsigned int  n_q_points_1d = degree + 1;
  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});

  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  HostVector     u(owned, relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement<dim>(), u);
  u.update_ghost_values();

  Portable::SurfaceTensionOperator<dim, double> op(mapping,
                                                   dof_handler,
                                                   surfactant_id,
                                                   n_q_points_1d);
  deallog << "surfactant faces: " << Utilities::MPI::sum(op.n_faces(), comm) << std::endl;

  using VectorType = typename Portable::SurfaceTensionOperator<dim, double>::VectorType;
  VectorType u_device(owned, comm);
  {
    LinearAlgebra::ReadWriteVector<double> rw(owned);
    rw.import_elements(u, VectorOperation::insert);
    u_device.import_elements(rw, VectorOperation::insert);
  }

  // the faces in the operator's order, their reference areas and histories
  std::vector<std::pair<typename DoFHandler<dim>::active_cell_iterator, unsigned int>> faces;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == surfactant_id)
          faces.emplace_back(cell, f);
  AssertDimension(faces.size(), op.n_faces());

  // degree 1: u is linear on the face, its area is that of the moved face
  if (degree == 1)
    {
      double error = 0.;
      for (unsigned int i = 0; i < faces.size(); ++i)
        {
          const double exact = moved_face_area<dim>(faces[i].first, faces[i].second);
          error =
            std::max(error,
                     std::abs(
                       deformed_area(
                         mapping, dof_handler, u, faces[i].first, faces[i].second, n_q_points_1d) -
                       exact) /
                       exact);
        }
      error = Utilities::MPI::max(error, comm);
      deallog << "areas of the moved faces: "
              << (error < 1e-12 ? "OK" : "FAILED " + std::to_string(error)) << std::endl;
    }

  const Portable::WiechertSurfactant<double> model;
  const double                               dt = 0.1;

  std::vector<double>                            areas(faces.size());
  std::vector<Portable::SurfactantState<double>> states(faces.size());
  for (unsigned int i = 0; i < faces.size(); ++i)
    {
      areas[i] =
        deformed_area(mapping, dof_handler, u, faces[i].first, faces[i].second, n_q_points_1d);
      // a history from the face position: Gamma_n in [0.5, 1.6], S_n = S_f (0.9 ... 1.1)
      const Point<dim> c = faces[i].first->face(faces[i].second)->center();
      const double     s = 0.5 * (1. + std::sin(7. * c[0] + 3. * c[1] + (dim == 3 ? c[2] : 0.)));
      states[i]          = {0.5 + 1.1 * s, areas[i] * (0.9 + 0.2 * (1. - s))};
    }

  Kokkos::View<Portable::SurfactantState<double> *, MemorySpace::Default::kokkos_space>
       states_device("states", faces.size());
  auto states_host = Kokkos::create_mirror_view(states_device);
  for (unsigned int i = 0; i < faces.size(); ++i)
    states_host(i) = states[i];
  Kokkos::deep_copy(states_device, states_host);

  const auto check =
    [&](const std::string &name, const std::vector<double> &gamma, const auto &tension)
  {
    VectorType residual(owned, comm);
    op.add_residual(residual, u_device, tension);

    // areas
    auto   areas_device = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), op.areas());
    double area_error   = 0.;
    for (unsigned int i = 0; i < faces.size(); ++i)
      area_error = std::max(area_error, std::abs(areas_device(i) - areas[i]) / areas[i]);
    area_error = Utilities::MPI::max(area_error, comm);

    // residual by differences of S_f in the DoFs of the face's cell
    HostVector reference(owned, DoFTools::extract_locally_active_dofs(dof_handler), comm);
    HostVector u_perturbed = u;
    u_perturbed.update_ghost_values();
    const double                         h = 1e-5;
    std::vector<types::global_dof_index> cell_dofs(fe.n_dofs_per_cell());
    for (unsigned int i = 0; i < faces.size(); ++i)
      {
        faces[i].first->get_dof_indices(cell_dofs);
        for (const types::global_dof_index dof : cell_dofs)
          {
            const double value = u_perturbed(dof);
            u_perturbed(dof)   = value + h;
            const double plus  = deformed_area(
              mapping, dof_handler, u_perturbed, faces[i].first, faces[i].second, n_q_points_1d);
            u_perturbed(dof)   = value - h;
            const double minus = deformed_area(
              mapping, dof_handler, u_perturbed, faces[i].first, faces[i].second, n_q_points_1d);
            u_perturbed(dof) = value;
            reference(dof) += gamma[i] * (plus - minus) / (2. * h);
          }
      }
    reference.compress(VectorOperation::add);

    HostVector difference(owned, comm);
    {
      LinearAlgebra::ReadWriteVector<double> rw(owned);
      rw.import_elements(residual, VectorOperation::insert);
      difference.import_elements(rw, VectorOperation::insert);
    }
    difference.add(-1., reference);
    const double residual_error = difference.l2_norm() / reference.l2_norm();

    // tangent: (R(u + h w) - R(u - h w)) / 2h, then vmult_add() at u
    VectorType w(owned, comm), u_shifted(owned, comm), plus(owned, comm), minus(owned, comm);
    {
      std::mt19937                           rng(17 + Utilities::MPI::this_mpi_process(comm));
      std::uniform_real_distribution<double> dist(-1., 1.);
      LinearAlgebra::ReadWriteVector<double> rw(owned);
      for (const auto i : owned)
        rw(i) = 0.1 * dist(rng);
      w.import_elements(rw, VectorOperation::insert);
    }
    const double h_tangent = 1e-6;
    u_shifted              = u_device;
    u_shifted.add(h_tangent, w);
    op.add_residual(plus, u_shifted, tension);
    u_shifted.add(-2. * h_tangent, w);
    op.add_residual(minus, u_shifted, tension);
    plus.add(-1., minus);
    plus *= 1. / (2. * h_tangent);

    VectorType tangent(owned, comm), scratch(owned, comm);
    op.add_residual(scratch, u_device, tension);
    op.vmult_add(tangent, w);
    tangent.add(-1., plus);
    const double tangent_error = tangent.l2_norm() / plus.l2_norm();

    // surface stress at u (the linearization of the last add_residual())
    const auto     sums = op.integrate_stress();
    Tensor<2, dim> stress_reference;
    double         gamma_area_reference = 0., area_reference = 0.;
    {
      const FEValuesExtractors::Vector displacement(0);
      FEFaceValues<dim>                fe_face_values(mapping,
                                       fe,
                                       QGaussSimplex<dim - 1>(n_q_points_1d),
                                       update_gradients | update_normal_vectors |
                                         update_JxW_values);
      std::vector<Tensor<2, dim>>      grads(fe_face_values.n_quadrature_points);
      for (unsigned int i = 0; i < faces.size(); ++i)
        {
          fe_face_values.reinit(faces[i].first, faces[i].second);
          fe_face_values[displacement].get_function_gradients(u, grads);
          for (unsigned int q = 0; q < grads.size(); ++q)
            {
              Tensor<2, dim> F = grads[q];
              for (unsigned int d = 0; d < dim; ++d)
                F[d][d] += 1.;
              const Tensor<2, dim> F_inv_T = transpose(invert(F));
              const Tensor<1, dim> n_star =
                determinant(F) * F_inv_T * fe_face_values.normal_vector(q);
              const Tensor<1, dim> n = n_star / n_star.norm();
              const double         a = n_star.norm() * fe_face_values.JxW(q);
              stress_reference += gamma[i] * fe_face_values.JxW(q) * n_star.norm() *
                                  (unit_symmetric_tensor<dim>() - outer_product(n, n)) * F_inv_T;
              gamma_area_reference += gamma[i] * a;
              area_reference += a;
            }
        }
      stress_reference     = Utilities::MPI::sum(stress_reference, comm);
      gamma_area_reference = Utilities::MPI::sum(gamma_area_reference, comm);
      area_reference       = Utilities::MPI::sum(area_reference, comm);
    }
    double stress_error = 0.;
    for (unsigned int c = 0; c < dim; ++c)
      for (unsigned int d = 0; d < dim; ++d)
        stress_error =
          std::max(stress_error,
                   std::abs(sums[c * dim + d] - stress_reference[c][d]) / stress_reference.norm());
    stress_error =
      std::max({stress_error,
                std::abs(sums[dim * dim] - gamma_area_reference) / gamma_area_reference,
                std::abs(sums[dim * dim + 1] - area_reference) / area_reference});

    deallog << name << ": areas "
            << (area_error < 1e-12 ? "OK" : "FAILED " + std::to_string(area_error)) << ", residual "
            << (residual_error < 1e-8 ? "OK" : "FAILED " + std::to_string(residual_error))
            << ", tangent "
            << (tangent_error < 1e-7 ? "OK" : "FAILED " + std::to_string(tangent_error))
            << ", stress "
            << (stress_error < 1e-12 ? "OK" : "FAILED " + std::to_string(stress_error))
            << std::endl;
  };

  check("constant gamma",
        std::vector<double>(faces.size(), 22.),
        Portable::ConstantSurfaceTension<double>{22.});

  std::vector<double> gamma(faces.size());
  unsigned int        n_regime[3] = {0, 0, 0};
  for (unsigned int i = 0; i < faces.size(); ++i)
    {
      gamma[i]                   = model.surface_tension(states[i], areas[i], dt);
      const double concentration = model.concentration(states[i], areas[i], dt);
      ++n_regime[concentration < 1. ? 0 : (concentration < model.concentration_max ? 1 : 2)];
    }
  deallog << "faces in regime 1, 2, 3: " << Utilities::MPI::sum(n_regime[0], comm) << " "
          << Utilities::MPI::sum(n_regime[1], comm) << " " << Utilities::MPI::sum(n_regime[2], comm)
          << std::endl;
  check("Wiechert", gamma, Portable::WiechertSurfaceTension<double>{model, states_device, dt});

  // normal load
  {
    const double scale = 2.5;
    VectorType   load(owned, comm);
    op.add_normal_load(load, scale);

    HostVector        reference(owned, DoFTools::extract_locally_active_dofs(dof_handler), comm);
    FEFaceValues<dim> fe_face_values(mapping,
                                     fe,
                                     QGaussSimplex<dim - 1>(n_q_points_1d),
                                     update_values | update_normal_vectors | update_JxW_values);
    std::vector<types::global_dof_index> cell_dofs(fe.n_dofs_per_cell());
    for (const auto &[cell, f] : faces)
      {
        fe_face_values.reinit(cell, f);
        cell->get_dof_indices(cell_dofs);
        for (unsigned int i = 0; i < cell_dofs.size(); ++i)
          {
            const unsigned int c     = fe.system_to_component_index(i).first;
            double             value = 0.;
            for (unsigned int q = 0; q < fe_face_values.n_quadrature_points; ++q)
              value += fe_face_values.normal_vector(q)[c] *
                       fe_face_values.shape_value_component(i, q, c) * fe_face_values.JxW(q);
            reference(cell_dofs[i]) += scale * value;
          }
      }
    reference.compress(VectorOperation::add);

    HostVector difference(owned, comm);
    {
      LinearAlgebra::ReadWriteVector<double> rw(owned);
      rw.import_elements(load, VectorOperation::insert);
      difference.import_elements(rw, VectorOperation::insert);
    }
    difference.add(-1., reference);
    const double error = difference.l2_norm() / reference.l2_norm();
    deallog << "normal load: " << (error < 1e-13 ? "OK" : "FAILED " + std::to_string(error))
            << std::endl;
  }

  // the history after the step, from the areas of the last residual: the
  // update of the note (written out in tests/kernels/surfactant_01) and pinned
  {
    op.update_states(states_device, model, dt, false);
    auto   updated = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), states_device);
    double error = 0., area = 0.;
    for (unsigned int i = 0; i < faces.size(); ++i)
      {
        const Portable::SurfactantState<double> next = model.next_state(states[i], areas[i], dt);
        error                                        = std::max({error,
                                                                 std::abs(updated(i).concentration - next.concentration),
                                                                 std::abs(updated(i).area - areas[i]) / areas[i]});
        area += areas[i];
      }
    const auto summary = op.summary(states_device, model);
    area               = Utilities::MPI::sum(area, comm);
    error              = Utilities::MPI::max(error, comm);
    deallog << "history update: " << (error < 1e-12 ? "OK" : "FAILED " + std::to_string(error))
            << ", summary area "
            << (std::abs(summary.area - area) < 1e-12 * area &&
                    std::abs(op.total_area() - area) < 1e-12 * area ?
                  "OK" :
                  "FAILED")
            << std::endl;

    op.update_states(states_device, model, dt, true);
    Kokkos::deep_copy(updated, states_device);
    // the equilibrium of the Langmuir kinetics at constant area
    const double equilibrium = model.k1 * model.c / (model.k1 * model.c + model.k2);
    bool         pinned      = true;
    for (unsigned int i = 0; i < faces.size(); ++i)
      pinned = pinned && std::abs(updated(i).concentration - equilibrium) < 1e-14 &&
               std::abs(updated(i).area - areas[i]) < 1e-12 * areas[i];
    pinned = Utilities::MPI::min(pinned ? 1 : 0, comm) == 1;
    deallog << "pinned history: " << (pinned ? "OK" : "FAILED") << std::endl;
  }
}

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>();
  test<2, 2>();
  test<3, 1>();
  test<3, 2>();
  test<3, 3>();
}
