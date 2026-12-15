// Declaration of the timing run of program.cc. Its definition is in
// elasticity_residual.templates.h; one translation unit per (material, degree)
// instantiates it (instantiation.cc.in, instantiations.cmake), so that the
// kernels of the combinations compile in parallel.

#ifndef elasticity_residual_h
#define elasticity_residual_h

#include <string>

#include "operators/portable_elasticity_operator.h"
#include "operators/portable_elasticity_operator_dealii.h"

using Number = double;

using MaterialLinear = dealii::Portable::LinearElasticMaterial<3, Number>;
using MaterialSvk    = dealii::Portable::SaintVenantKirchhoffMaterial<3, Number>;
using MaterialOgden  = dealii::Portable::OgdenMaterial<3, Number>;

// the stored levels 2 .. 5 of OgdenLinearization
template <dealii::Portable::OgdenLinearization linearization>
using MaterialOgdenLevel =
  dealii::Portable::OgdenMaterial<3,
                                  Number,
                                  dealii::Portable::EigenSolver::closed_form,
                                  linearization>;
using MaterialOgden2 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::eigenvectors>;
using MaterialOgden3 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::stretches>;
using MaterialOgden4 =
  MaterialOgdenLevel<dealii::Portable::OgdenLinearization::stress_coefficients>;
using MaterialOgden5 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::folded>;

// nothing stored: grad u recomputed
using MaterialSvk0   = dealii::Portable::RecomputedLinearization<3, Number, MaterialSvk>;
using MaterialOgden0 = dealii::Portable::RecomputedLinearization<3, Number, MaterialOgden>;

// ogden with the Jacobi eigensolver in place of the closed form
using MaterialOgdenJacobi =
  dealii::Portable::OgdenMaterial<3, Number, dealii::Portable::EigenSolver::jacobi>;

// mesh_file: a Gmsh mesh in place of the box, or empty
// operator_only: without vmult_dealii, _benchmark, _bk3 and _portable
template <int degree, typename Material>
int
run(const double       target_n_dofs,
    const int          n_repetitions,
    const unsigned int cells_per_batch,
    const std::string &mesh_file,
    const bool         operator_only);

#endif
