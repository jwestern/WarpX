/* Copyright 2025 Nathan Cook
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

 // Source/Particles/Pusher/ComputeBlendedAlpha.H
#ifndef WARPX_PARTICLES_PUSHER_COMPUTEBLENDEDALPHA_H_
#define WARPX_PARTICLES_PUSHER_COMPUTEBLENDEDALPHA_H_

#include "Utils/WarpXConst.H"

#include <AMReX_Algorithm.H>
#include <AMReX_REAL.H>
#include <cmath>


/** \brief Compute the blending coefficient alpha for the 
 *         Blended particle pusher given the values of the
 *         magnetic field at the particle location `Bx`, `By`, `Bz`
 *         and the particle momentum `ux`, `uy`, `uz` (gamma*v), which
 *         sets the relativistic cyclotron frequency |q| B / (gamma m).
 *
 *  gamma is that in the frame moving at the E x B velocity v_E, gamma - u.v_E/c^2: the gamma
 *  of the lab frame oscillates with the gyration, which would add up to 11 percent to the
 *  E x B drift of a 500 keV electron. Where |E| >= c|B|, there is no such frame, and alpha is 1. */
AMREX_GPU_HOST_DEVICE AMREX_INLINE
void ComputeBlendedAlpha(
    amrex::ParticleReal& alpha_gc,
    const amrex::ParticleReal Ex, const amrex::ParticleReal Ey, const amrex::ParticleReal Ez,
    const amrex::ParticleReal Bx, const amrex::ParticleReal By, const amrex::ParticleReal Bz,
    const amrex::ParticleReal ux, const amrex::ParticleReal uy, const amrex::ParticleReal uz,
    const amrex::ParticleReal q, const amrex::ParticleReal m, const amrex::Real dt )
{
    using namespace amrex::literals;

    constexpr amrex::ParticleReal inv_c2 = 1._prt/(PhysConst::c*PhysConst::c);
    const amrex::ParticleReal B2 = Bx*Bx + By*By + Bz*Bz;
    if (B2 <= (Ex*Ex + Ey*Ey + Ez*Ez)*inv_c2) {
        alpha_gc = 1._prt;
        return;
    }
    const amrex::ParticleReal u_dot_vE =
        (ux*(Ey*Bz - Ez*By) + uy*(Ez*Bx - Ex*Bz) + uz*(Ex*By - Ey*Bx))/B2;
    const amrex::ParticleReal gamma = std::sqrt(1._prt + (ux*ux + uy*uy + uz*uz)*inv_c2);
    const amrex::ParticleReal inv_gamma = 1._prt/amrex::max(1._prt, gamma - u_dot_vE*inv_c2);
    const amrex::ParticleReal Bmag = std::sqrt(B2);
    const amrex::ParticleReal omega_c = std::abs(q)*Bmag*inv_gamma/m;

    alpha_gc = 1._prt/std::sqrt(1._prt + (0.5_prt*omega_c*dt)*(0.5_prt*omega_c*dt));

}

#endif