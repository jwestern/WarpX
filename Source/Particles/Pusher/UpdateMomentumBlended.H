/* Copyright 2019 David Grote, Maxence Thevenet, Remi Lehe
 * Weiqun Zhang
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_PARTICLES_PUSHER_UPDATEMOMENTUM_BLENDED_H_
#define WARPX_PARTICLES_PUSHER_UPDATEMOMENTUM_BLENDED_H_

#include "Utils/WarpXAlgorithmSelection.H"
#include "Utils/WarpXConst.H"
#include "Particles/Pusher/UpdateMomentumBoris.H"

#include <AMReX_REAL.H>

#include <cmath>

/** \brief Apply the change of momentum over a time `h` that is due to the gradient of |B| and that
 *         the position update removes from the Boris orbit, i.e. the fraction (1 - alpha) of it */
AMREX_GPU_HOST_DEVICE AMREX_INLINE
void UpdateMomentumBlendedGradB(
    amrex::ParticleReal& ux, amrex::ParticleReal& uy, amrex::ParticleReal& uz,
    const amrex::ParticleReal Ex, const amrex::ParticleReal Ey, const amrex::ParticleReal Ez,
    const amrex::ParticleReal Bx, const amrex::ParticleReal By, const amrex::ParticleReal Bz,
    const amrex::ParticleReal gradBx, const amrex::ParticleReal gradBy, const amrex::ParticleReal gradBz,
    const amrex::ParticleReal alpha_gc, const amrex::Real h)
{
    using namespace amrex::literals;

    if (alpha_gc >= 1._prt) { return; }

    constexpr auto inv_c2 = PhysConst::inv_c2_v<amrex::ParticleReal>;
    const amrex::ParticleReal inv_gamma = 1._prt/std::sqrt(1._prt + (ux*ux + uy*uy + uz*uz)*inv_c2);

    // alpha < 1 ensures that B is not zero
    const amrex::ParticleReal invB = 1._prt/std::sqrt(Bx*Bx + By*By + Bz*Bz);
    const amrex::ParticleReal bx = Bx*invB;
    const amrex::ParticleReal by = By*invB;
    const amrex::ParticleReal bz = Bz*invB;

    const amrex::ParticleReal upar = ux*bx + uy*by + uz*bz;
    amrex::ParticleReal uperp_x = ux - upar*bx;
    amrex::ParticleReal uperp_y = uy - upar*by;
    amrex::ParticleReal uperp_z = uz - upar*bz;

    const amrex::ParticleReal coeff = (1._prt - alpha_gc)*0.5_prt*invB*h;

    // When the E x B drift carries the particle to a different |B|, u_perp^2 changes in proportion
    // to |B| (conservation of mu): d(u_perp)/dt = (1 - alpha) * u_perp * (v_E.gradB) / (2 * B)
    const amrex::ParticleReal vE_dot_gradB = ( (Ey*bz - Ez*by)*gradBx
                                             + (Ez*bx - Ex*bz)*gradBy
                                             + (Ex*by - Ey*bx)*gradBz )*invB;
    const amrex::ParticleReal dscale = std::expm1(coeff*vE_dot_gradB);
    ux += dscale*uperp_x;
    uy += dscale*uperp_y;
    uz += dscale*uperp_z;
    uperp_x += dscale*uperp_x;
    uperp_y += dscale*uperp_y;
    uperp_z += dscale*uperp_z;
    const amrex::ParticleReal uperp =
        std::sqrt(uperp_x*uperp_x + uperp_y*uperp_y + uperp_z*uperp_z);

    // Mirror force
    // The magnetic force does no work, so the correction is a rotation of u in the plane
    // of u and B, which exchanges parallel and perpendicular momentum at constant |u|:
    //   dtheta = (1 - alpha) * u_perp * (b.gradB) * dt / (2 * gamma * B)
    // To first order this is du_par = -(1 - alpha) * mu/(gamma*m) * (b.gradB) * dt.
    // See R.H. Cohen et al., "Large-timestep mover for particle simulations of
    // arbitrarily magnetized species", Nucl. Instrum. Methods A 577, 52 (2007), section 2.
    // Here u_perp is centered on the rotation (one corrector iteration), instead of taken
    // from the old momentum: otherwise mu drifts from bounce to bounce, in proportion to dt.
    if (uperp > 0._prt) {
        const amrex::ParticleReal bdotGradB = bx*gradBx + by*gradBy + bz*gradBz;
        const amrex::ParticleReal rate = coeff*bdotGradB*inv_gamma;
        const amrex::ParticleReal half_dtheta = 0.5_prt*rate*uperp;
        const amrex::ParticleReal uperp_mid = uperp*std::cos(half_dtheta) + upar*std::sin(half_dtheta);
        const amrex::ParticleReal dtheta = rate*uperp_mid;

        const amrex::ParticleReal sin_dtheta = std::sin(dtheta);
        const amrex::ParticleReal sin_half = std::sin(0.5_prt*dtheta);
        const amrex::ParticleReal cos_dtheta_m1 = -2._prt*sin_half*sin_half;

        // Add the changes of the parallel and perpendicular momentum
        const amrex::ParticleReal dupar = upar*cos_dtheta_m1 - uperp*sin_dtheta;
        const amrex::ParticleReal dperp_scale = cos_dtheta_m1 + (upar/uperp)*sin_dtheta;

        ux += dupar*bx + dperp_scale*uperp_x;
        uy += dupar*by + dperp_scale*uperp_y;
        uz += dupar*bz + dperp_scale*uperp_z;
    }
}

/** \brief Update the particle's momentum over a timestep,
 *    given the value of its momenta `ux`, `uy`, `uz`
 *    fields Ex, Ey, Ez, Bx, By, Bz, gradients gradBx, gradBy, gradBz
 *    and pre-computed alpha.
 *
 *  This is a Boris push between two halves of the mirror force. With the whole mirror force after
 *  the Boris push, the bounce amplitude in a mirror with an electric field changes steadily.
 *  Like the Boris push, it can be split into a first and a second half. */

AMREX_GPU_HOST_DEVICE AMREX_INLINE
void UpdateMomentumBlended(
    amrex::ParticleReal& ux, amrex::ParticleReal& uy, amrex::ParticleReal& uz,
    const amrex::ParticleReal Ex, const amrex::ParticleReal Ey, const amrex::ParticleReal Ez,
    const amrex::ParticleReal Bx, const amrex::ParticleReal By, const amrex::ParticleReal Bz,
    const amrex::ParticleReal q, const amrex::ParticleReal m, const amrex::Real dt,
    const amrex::ParticleReal gradBx, const amrex::ParticleReal gradBy, const amrex::ParticleReal gradBz,
    const amrex::ParticleReal alpha_gc, const amrex::ParticleReal /*mu_gc*/,
    MomentumPushType momentum_push_type = MomentumPushType::Full)
{
    using namespace amrex::literals;

    if (momentum_push_type != MomentumPushType::SecondHalf) {
        UpdateMomentumBlendedGradB(ux, uy, uz, Ex, Ey, Ez, Bx, By, Bz,
                                   gradBx, gradBy, gradBz, alpha_gc, 0.5_rt*dt);
    }
    UpdateMomentumBoris(ux, uy, uz, Ex, Ey, Ez, Bx, By, Bz, q, m, dt, momentum_push_type);
    if (momentum_push_type != MomentumPushType::FirstHalf) {
        UpdateMomentumBlendedGradB(ux, uy, uz, Ex, Ey, Ez, Bx, By, Bz,
                                   gradBx, gradBy, gradBz, alpha_gc, 0.5_rt*dt);
    }
}

#endif // WARPX_PARTICLES_PUSHER_UPDATEMOMENTUM_BLENDED_H_
