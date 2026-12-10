// Declarations of program.cc. The timing run is in
// elasticity_residual_tet.templates.h; one translation unit per (material,
// degree) instantiates it (instantiation.cc.in, instantiations.cmake), so that
// the kernels of the combinations compile in parallel.

#ifndef elasticity_residual_tet_h
#define elasticity_residual_tet_h

#include <cstddef>
#include <string>

#include "operators/portable_elasticity_operator.h"

#ifndef ELASTICITY_RESIDUAL_TET_NUMBER
#  define ELASTICITY_RESIDUAL_TET_NUMBER double
#endif
using Number = ELASTICITY_RESIDUAL_TET_NUMBER;

// parts = operator
extern bool operator_only;

using MaterialLinear = dealii::Portable::LinearElasticMaterial<3, Number>;
using MaterialSvk    = dealii::Portable::SaintVenantKirchhoffMaterial<3, Number>;
using MaterialOgden  = dealii::Portable::OgdenMaterial<3, Number>;

template <dealii::Portable::OgdenLinearization level>
using MaterialOgdenLevel =
  dealii::Portable::OgdenMaterial<3, Number, dealii::Portable::EigenSolver::closed_form, level>;
using MaterialOgden2 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::eigenvectors>;
using MaterialOgden3 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::stretches>;
using MaterialOgden4 =
  MaterialOgdenLevel<dealii::Portable::OgdenLinearization::stress_coefficients>;
using MaterialOgden5 = MaterialOgdenLevel<dealii::Portable::OgdenLinearization::folded>;

// nothing stored
template <typename Material>
using Level0         = dealii::Portable::RecomputedLinearization<3, Number, Material>;
using MaterialSvk0   = Level0<MaterialSvk>;
using MaterialOgden0 = Level0<MaterialOgden>;

// geometry, layout and n_q_points chosen at run time
template <unsigned int degree, typename Material>
int
run_instance(const std::string &material_name,
             const std::string &geometry,
             const std::string &layout,
             const unsigned int nq,
             const std::size_t  n_elements,
             const int          n_repetitions);

#endif
