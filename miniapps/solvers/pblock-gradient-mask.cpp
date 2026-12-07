// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.
//
//    -----------------------------------------------------------------
//    Block gradient mask miniapp: reassemble only the blocks that change
//    -----------------------------------------------------------------
//
// Newton's method for a nearly incompressible solid at small strain in the
// mixed displacement-pressure (u-p) formulation, with Taylor-Hood elements:
//
//    -div(s(u)) - grad(p) = f,     div(u) - p/kappa = 0,
//
// with u = 0 on the boundary. The deviatoric stress follows a power law in the
// equivalent shear strain g = sqrt(2 e:e), e = dev(eps(u)):
//
//    s = 2 mu(g) e,     mu(g) = mu0 (1 + (g/g0)^2)^((n-1)/2).
//
// The incompressibility constraint is linear, so the Jacobian is
//
//    J(u) = [ A(u)  D^T       ]   A(u): deviatoric tangent, depends on u
//           [ D     -M/kappa  ]   D, M: divergence and pressure mass, constant
//
// Only block (0,0) changes between Newton iterations. The form has one
// integrator per group of blocks, each declaring its blocks with
// GetGradientBlockPattern():
//
//    DeviatoricIntegrator        (0,0)
//    DivergenceIntegrator        (0,1), (1,0)
//    PressureMassIntegrator      (1,1)
//
// After the first iteration the miniapp calls GetGradient(x, mask) with only
// (0,0) set. The form then skips the two constant integrators, and does no
// sparse assembly, parallel triple product or essential-dof elimination for
// the three constant blocks. The operator it returns holds block (0,0) only;
// the blocks of the first iteration stay valid until they are requested again,
// so the miniapp keeps them in its own BlockOperator and replaces (0,0) there.
// With -full the miniapp reassembles all blocks at every iteration, for
// comparison.
//
// Sample runs:  mpirun -np 4 pblock-gradient-mask
//               mpirun -np 4 pblock-gradient-mask -full
//               mpirun -np 4 pblock-gradient-mask -d 2 -n 128
//               mpirun -np 8 pblock-gradient-mask -n 24 -pn 0.3

#include "mfem.hpp"
#include <iostream>

using namespace std;
using namespace mfem;

namespace
{

/// Size zero marks an element vector or matrix the integrator does not provide.
void Skip(Vector &v) { v.SetSize(0); }
void Skip(DenseMatrix &m) { m.SetSize(0, 0); }

/// (0,0): (s(u), eps(v)) - (f, v) with the power-law deviatoric stress.
class DeviatoricIntegrator : public BlockNonlinearFormIntegrator
{
   real_t mu0, g0, n;
   VectorCoefficient &force;
   Vector shape, f;
   DenseMatrix dshape, grad_u, dev, dev_dshape, stiffness;

   /// Sets dev = dev(sym(grad_u)), in-plane part; returns mu(g) and, in
   /// @a coupling, the coefficient c of the tangent 2 mu I_dev + c e (x) e.
   real_t Deviator(real_t &coupling)
   {
      const int dim = grad_u.Height();
      real_t trace = 0.0;
      for (int c = 0; c < dim; c++) { trace += grad_u(c,c); }
      real_t ee = 0.0;
      for (int c = 0; c < dim; c++)
      {
         for (int d = 0; d < dim; d++)
         {
            dev(c,d) = 0.5*(grad_u(c,d) + grad_u(d,c)) -
                       (c == d ? trace/3.0 : 0.0);
            ee += dev(c,d)*dev(c,d);
         }
      }
      if (dim == 2) { ee += trace*trace/9.0; } // e_zz in plane strain
      const real_t growth = 1.0 + 2.0*ee/(g0*g0);
      const real_t m = 0.5*(n - 1.0);
      coupling = 8.0*mu0*m*pow(growth, m - 1.0)/(g0*g0);
      return mu0*pow(growth, m);
   }

public:
   DeviatoricIntegrator(real_t mu0_, real_t g0_, real_t n_,
                        VectorCoefficient &force_)
      : mu0(mu0_), g0(g0_), n(n_), force(force_) { }

   void GetGradientBlockPattern(Array2D<int> &pattern) const override
   {
      pattern = 0;
      pattern(0,0) = 1;
   }

   void AssembleElementVector(const Array<const FiniteElement *> &el,
                              ElementTransformation &Tr,
                              const Array<const Vector *> &elfun,
                              const Array<Vector *> &elvec) override
   {
      const int nd = el[0]->GetDof(), dim = el[0]->GetDim();
      shape.SetSize(nd);
      dshape.SetSize(nd, dim);
      grad_u.SetSize(dim, dim);
      dev.SetSize(dim, dim);
      const DenseMatrix U(elfun[0]->GetData(), nd, dim);
      elvec[0]->SetSize(nd*dim);
      *elvec[0] = 0.0;
      DenseMatrix R(elvec[0]->GetData(), nd, dim);
      Skip(*elvec[1]);

      const IntegrationRule &ir = IntRules.Get(el[0]->GetGeomType(),
                                               2*el[0]->GetOrder() + 1);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         const real_t w = ip.weight * Tr.Weight();
         el[0]->CalcShape(ip, shape);
         el[0]->CalcPhysDShape(Tr, dshape);
         MultAtB(U, dshape, grad_u); // grad_u(c,d) = d u_c / d x_d
         real_t coupling;
         const real_t mu = Deviator(coupling);
         force.Eval(f, Tr, ip);
         for (int c = 0; c < dim; c++)
         {
            for (int a = 0; a < nd; a++)
            {
               real_t r = -f(c)*shape(a);
               for (int d = 0; d < dim; d++)
               {
                  r += 2.0*mu*dev(c,d)*dshape(a,d);
               }
               R(a,c) += w*r;
            }
         }
      }
   }

   void AssembleElementGrad(const Array<const FiniteElement *> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override
   {
      const int nd = el[0]->GetDof(), dim = el[0]->GetDim();
      dshape.SetSize(nd, dim);
      grad_u.SetSize(dim, dim);
      dev.SetSize(dim, dim);
      dev_dshape.SetSize(nd, dim);
      stiffness.SetSize(nd, nd);
      const DenseMatrix U(elfun[0]->GetData(), nd, dim);
      DenseMatrix &A = *elmats(0,0);
      A.SetSize(nd*dim, nd*dim);
      A = 0.0;
      Skip(*elmats(0,1));
      Skip(*elmats(1,0));
      Skip(*elmats(1,1));

      const IntegrationRule &ir = IntRules.Get(el[0]->GetGeomType(),
                                               2*el[0]->GetOrder() + 1);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         const real_t w = ip.weight * Tr.Weight();
         el[0]->CalcPhysDShape(Tr, dshape);
         MultAtB(U, dshape, grad_u);
         real_t coupling;
         const real_t mu = Deviator(coupling);
         Mult(dshape, dev, dev_dshape); // dev_dshape(a,c) = e(c,:) . grad N_a
         MultAAt(dshape, stiffness);
         for (int c = 0; c < dim; c++)
         {
            for (int d = 0; d < dim; d++)
            {
               for (int a = 0; a < nd; a++)
               {
                  for (int b = 0; b < nd; b++)
                  {
                     real_t k = mu*dshape(a,d)*dshape(b,c) -
                                2.0/3.0*mu*dshape(a,c)*dshape(b,d) +
                                coupling*dev_dshape(a,c)*dev_dshape(b,d);
                     if (c == d) { k += mu*stiffness(a,b); }
                     A(c*nd + a, d*nd + b) += w*k;
                  }
               }
            }
         }
      }
   }
};

/// (0,1) and (1,0): (p, div v) and (div u, q). Constant blocks.
class DivergenceIntegrator : public BlockNonlinearFormIntegrator
{
   Vector pshape, divshape;
   DenseMatrix dshape;

public:
   void GetGradientBlockPattern(Array2D<int> &pattern) const override
   {
      pattern = 0;
      pattern(0,1) = pattern(1,0) = 1;
   }

   /// D(b, c*nd + a) = (psi_b, d phi_a / d x_c) on this element.
   void Divergence(const Array<const FiniteElement *> &el,
                   ElementTransformation &Tr, DenseMatrix &D)
   {
      const int nd = el[0]->GetDof(), dim = el[0]->GetDim();
      const int np = el[1]->GetDof();
      pshape.SetSize(np);
      dshape.SetSize(nd, dim);
      divshape.SetSize(nd*dim);
      D.SetSize(np, nd*dim);
      D = 0.0;
      const IntegrationRule &ir = IntRules.Get(el[0]->GetGeomType(),
                                               el[0]->GetOrder() + el[1]->GetOrder());
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el[1]->CalcShape(ip, pshape);
         el[0]->CalcPhysDShape(Tr, dshape);
         dshape.GradToDiv(divshape);
         AddMult_a_VWt(ip.weight * Tr.Weight(), pshape, divshape, D);
      }
   }

   void AssembleElementVector(const Array<const FiniteElement *> &el,
                              ElementTransformation &Tr,
                              const Array<const Vector *> &elfun,
                              const Array<Vector *> &elvec) override
   {
      DenseMatrix D;
      Divergence(el, Tr, D);
      elvec[0]->SetSize(D.Width());
      elvec[1]->SetSize(D.Height());
      D.MultTranspose(*elfun[1], *elvec[0]);
      D.Mult(*elfun[0], *elvec[1]);
   }

   void AssembleElementGrad(const Array<const FiniteElement *> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override
   {
      Divergence(el, Tr, *elmats(1,0));
      elmats(0,1)->Transpose(*elmats(1,0));
      Skip(*elmats(0,0));
      Skip(*elmats(1,1));
   }
};

/// (1,1): -(p, q)/kappa. Constant block.
class PressureMassIntegrator : public BlockNonlinearFormIntegrator
{
   real_t kappa;
   Vector pshape;

public:
   PressureMassIntegrator(real_t kappa_) : kappa(kappa_) { }

   void GetGradientBlockPattern(Array2D<int> &pattern) const override
   {
      pattern = 0;
      pattern(1,1) = 1;
   }

   void Mass(const FiniteElement &el, ElementTransformation &Tr, DenseMatrix &M)
   {
      const int np = el.GetDof();
      pshape.SetSize(np);
      M.SetSize(np, np);
      M = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder());
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, pshape);
         AddMult_a_VVt(-ip.weight * Tr.Weight() / kappa, pshape, M);
      }
   }

   void AssembleElementVector(const Array<const FiniteElement *> &el,
                              ElementTransformation &Tr,
                              const Array<const Vector *> &elfun,
                              const Array<Vector *> &elvec) override
   {
      DenseMatrix M;
      Mass(*el[1], Tr, M);
      elvec[1]->SetSize(M.Height());
      M.Mult(*elfun[1], *elvec[1]);
      Skip(*elvec[0]);
   }

   void AssembleElementGrad(const Array<const FiniteElement *> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override
   {
      Mass(*el[1], Tr, *elmats(1,1));
      Skip(*elmats(0,0));
      Skip(*elmats(0,1));
      Skip(*elmats(1,0));
   }
};

/// A rotational body force; a gradient force would only raise the pressure.
void Force(const Vector &x, Vector &f)
{
   f = 0.0;
   f(0) = -(x(1) - 0.5);
   f(1) = x(0) - 0.5;
   if (x.Size() == 3) { f *= sin(M_PI * x(2)); }
}

} // namespace

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   int dim = 3, n = 16, order = 2, max_newton = 30;
   real_t mu0 = 1.0, kappa = 1e4, g0 = 0.01, pn = 0.5, load = 1.0;
   real_t rel_tol = 1e-8;
   bool full = false;

   OptionsParser args(argc, argv);
   args.AddOption(&dim, "-d", "--dim", "Space dimension (2 or 3).");
   args.AddOption(&n, "-n", "--elements", "Elements per direction.");
   args.AddOption(&order, "-o", "--order",
                  "Displacement order; pressure is one lower.");
   args.AddOption(&mu0, "-mu", "--shear-modulus", "Initial shear modulus.");
   args.AddOption(&kappa, "-kappa", "--bulk-modulus", "Bulk modulus.");
   args.AddOption(&g0, "-g0", "--reference-strain",
                  "Shear strain at which the power law sets in.");
   args.AddOption(&pn, "-pn", "--power-law-exponent",
                  "Power-law exponent; 1 is linear elasticity.");
   args.AddOption(&load, "-load", "--load", "Body force magnitude.");
   args.AddOption(&rel_tol, "-rtol", "--newton-rtol",
                  "Newton relative tolerance.");
   args.AddOption(&full, "-full", "--full-gradient", "-mask", "--masked-gradient",
                  "Reassemble all gradient blocks at every Newton iteration, "
                  "or only block (0,0) after the first.");
   args.ParseCheck();

   Mesh serial_mesh = dim == 2 ?
                      Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL) :
                      Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   serial_mesh.Clear();

   H1_FECollection ufec(order, dim), pfec(order - 1, dim);
   // byVDIM is the ordering HypreBoomerAMG::SetSystemsOptions() expects.
   ParFiniteElementSpace ufes(&mesh, &ufec, dim, Ordering::byVDIM);
   ParFiniteElementSpace pfes(&mesh, &pfec);
   Array<ParFiniteElementSpace *> spaces({&ufes, &pfes});

   VectorFunctionCoefficient unit_force(dim, Force);
   ScalarVectorProductCoefficient force(load, unit_force);
   ParBlockNonlinearForm form(spaces);
   form.AddDomainIntegrator(new DeviatoricIntegrator(mu0, g0, pn, force));
   form.AddDomainIntegrator(new DivergenceIntegrator);
   form.AddDomainIntegrator(new PressureMassIntegrator(kappa));

   Array<int> u_ess(mesh.bdr_attributes.Max()), p_ess(mesh.bdr_attributes.Max());
   u_ess = 1;
   p_ess = 0;
   Array<Array<int> *> ess({&u_ess, &p_ess});
   Array<Vector *> no_rhs(2);
   no_rhs = nullptr;
   form.SetEssentialBC(ess, no_rhs);

   // Block-diagonal preconditioner: AMG for A(u), and the pressure mass
   // matrix scaled by 1/mu0, assembled once, for the Schur complement.
   ParBilinearForm pmass(&pfes);
   ConstantCoefficient inv_mu(1.0 / mu0);
   pmass.AddDomainIntegrator(new MassIntegrator(inv_mu));
   pmass.Assemble();
   pmass.Finalize();
   std::unique_ptr<HypreParMatrix> Mp(pmass.ParallelAssemble());
   HypreDiagScale schur(*Mp);
   BlockDiagonalPreconditioner prec(form.GetBlockTrueOffsets());
   prec.SetDiagonalBlock(1, &schur);

   GMRESSolver gmres(MPI_COMM_WORLD);
   gmres.SetRelTol(1e-6);
   gmres.SetMaxIter(1000);
   gmres.SetKDim(200);
   gmres.SetPrintLevel(-1);
   gmres.SetPreconditioner(prec);

   const HYPRE_BigInt u_size = ufes.GlobalTrueVSize();
   const HYPRE_BigInt p_size = pfes.GlobalTrueVSize();
   if (Mpi::Root())
   {
      mfem::out << "Displacement/pressure true dofs: " << u_size << " / "
                << p_size << "\nGradient: "
                << (full ? "all blocks at every iteration"
                    : "block (0,0) only after the first")
                << "\n\n it     ||r||      gmres  assembly(s)  solve(s)\n";
   }

   Array2D<int> all_blocks(2, 2), deviatoric_only(2, 2);
   all_blocks = 1;
   deviatoric_only = 0;
   deviatoric_only(0,0) = 1;

   // The Jacobian of the solve, composed from blocks owned by the form.
   BlockOperator jacobian(form.GetBlockTrueOffsets());

   BlockVector x(form.GetBlockTrueOffsets()), r(form.GetBlockTrueOffsets());
   Vector dx(x.Size());
   x = 0.0;
   real_t norm0 = 0.0, assembly_first = 0.0, assembly_rest = 0.0;
   real_t solve_first = 0.0, solve_rest = 0.0;
   int later_iterations = 0;
   for (int it = 0; it < max_newton; it++)
   {
      form.Mult(x, r);
      const real_t norm = sqrt(InnerProduct(MPI_COMM_WORLD, r, r));
      if (it == 0) { norm0 = norm; }
      if (norm <= rel_tol * norm0)
      {
         if (Mpi::Root()) { mfem::out << setw(3) << it << setw(13) << norm << '\n'; }
         break;
      }

      MPI_Barrier(MPI_COMM_WORLD);
      const real_t t0 = MPI_Wtime();
      const bool first = (it == 0);
      const Array2D<int> &mask = (first || full) ? all_blocks : deviatoric_only;
      BlockOperator &assembled = form.GetGradient(x, mask);
      for (int i = 0; i < 2; i++)
      {
         for (int j = 0; j < 2; j++)
         {
            if (mask(i,j)) { jacobian.SetBlock(i, j, &assembled.GetBlock(i, j)); }
         }
      }
      MPI_Barrier(MPI_COMM_WORLD);
      const real_t t1 = MPI_Wtime();

      HypreBoomerAMG amg(dynamic_cast<HypreParMatrix &>(jacobian.GetBlock(0, 0)));
      amg.SetSystemsOptions(dim);
      amg.SetPrintLevel(0);
      prec.SetDiagonalBlock(0, &amg);
      gmres.SetOperator(jacobian);
      dx = 0.0;
      gmres.Mult(r, dx);
      x -= dx;
      MPI_Barrier(MPI_COMM_WORLD);
      const real_t t2 = MPI_Wtime();

      (first ? assembly_first : assembly_rest) += t1 - t0;
      (first ? solve_first : solve_rest) += t2 - t1;
      later_iterations += !first;
      if (Mpi::Root())
      {
         mfem::out << setw(3) << it << setw(13) << norm << setw(8)
                   << gmres.GetNumIterations() << setw(12) << t1 - t0
                   << setw(11) << t2 - t1 << '\n';
      }
   }

   if (Mpi::Root())
   {
      mfem::out << "\nGradient assembly, first iteration: " << assembly_first
                << " s\nGradient assembly, later iterations: " << assembly_rest
                << " s (" << later_iterations << " iterations, "
                << (later_iterations ? assembly_rest / later_iterations : 0.0)
                << " s each)\nLinear solve, first iteration: " << solve_first
                << " s\nLinear solve, later iterations: " << solve_rest
                << " s\n";
   }
   return 0;
}
