"""
Main waveform generation module.

Copyright (c) 2026 Gonzalo Morras (gonzalo.morras@aei.mpg.de)

This file is part of pyEFPEHM.
Licensed under the Apache License. See the LICENSE file in the project root for details.
"""

import numpy as np
import warnings

from pyEFPEHM.utils.utils import *
from pyEFPEHM.utils.wigner import *
from pyEFPEHM.utils.cython_utils import my_cgroup_idxs_by_vals
from pyEFPEHM.utils.constants import t_sun_s, Mpc_s
from pyEFPEHM.waveform.functions import *
from pyEFPEHM.waveform.amplitudes import *
from scipy.interpolate import CubicSpline

#Class to compute a post-Newtonian eccentric and precessing waveform. We mostly follow arXiv:2604.11903, arxiv:2502.03929, arxiv:2106.10291 and arXiv:1801.08542, and for the amplitudes, arxiv:2507.00169
class pyEFPE:

	def __init__(self, parameters):
	
		r"""
		Initialize the class with the given parameters.
		
		``parameters`` is a dictionary in which we expect to find the following
		
		Parameters

		-----------  Physical parameters for waveform generation -----------

		mass1 : float
			Mass of companion 1, in solar masses - Required
		mass2 : float
			Mass of companion 2, in solar masses - Required
		eccentricity : float
			Eccentricity at reference frequency - Default: 0
		spin1x : float
			x-component of dimensionless spin of companion 1 at reference frequency - Default: 0
			Components in the LAL source frame at the reference frequency, in which z is along the Newtonian orbital angular momentum L and x along the unit vector from companion 2 to companion 1
		spin1y : float
			y-component of dimensionless spin of companion 1 at reference frequency - Default: 0
		spin1z : float
			z-component of dimensionless spin of companion 1 at reference frequency - Default: 0
		spin2x : float
			x-component of dimensionless spin of companion 2 at reference frequency - Default: 0
		spin2y : float
			y-component of dimensionless spin of companion 2 at reference frequency - Default: 0
		spin2z : float
			z-component of dimensionless spin of companion 2 at reference frequency - Default: 0
		distance : float
			Distance to the source, in Mpc - Default: 100 Mpc
		inclination : float
			Angle between orbital angular momentum and vector from binary to observer (N) at reference frequency.
			Measured in radians, between 0 and Pi. - Default: 0
			Together with `phase` it fixes N in the source frame, N = (sin(inclination)*cos(pi/2 - phase), sin(inclination)*sin(pi/2 - phase), cos(inclination))
			This is the LAL convention h_+ - i h_x = sum_{lm} h_{lm} {}_{-2}Y_{lm}(inclination, pi/2 - phase)
		f22_start : float
			Starting waveform generation frequency of 22 mode, in Hz 
			We have f_orbital_start = 0.5*f22_start - Default: 20 Hz
		f22_ref : float
			Reference waveform frequency of 22 mode, in Hz
			We have f_orbital_ref = 0.5*f22_ref. If None, then f22_ref = f22_start. - Default: None
		f22_end : float or None
			Maximum 22 mode frequency the orbital motion is computed up to, in Hz
			If it is None, we compute all the way to the ISCO. Otherwise, we have f_orbital_end = min(0.5*f22_end, f_ISCO) - Default: None
		max_duration : float or None
			Maximum duration (in seconds) up to which to compute the orbital motion, measured from f22_start
			If f22_ref > f22_start, max_duration must be large enough for the evolution to reach f22_ref, otherwise a ValueError is raised
			If it is None, we compute all the way to the ISCO - Default: None
		phase : float
			Reference orbital phase, in radians - Default: 0
			This is the LAL reference phase phiRef, the angle on the orbital plane from the ascending node to companion 1
			For eccentric orbits it is the mean orbital phase, so companion 1 is on the source frame x axis only up to the difference between the true and mean anomalies
		mean_anomaly : float
			Reference mean anomaly of quasi-Keplerian parametrization - Default: 0
			(The keys e_start, phi_start and mean_anomaly_start are accepted as deprecated aliases of eccentricity, phase and mean_anomaly)
		mode_array: array_like of shape (N,2) or None
			Array containing [l, m] GW modes to take into account. Only 1PN modes are implemented ([[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[3,3],[4,0],[4,2],[4,4]])
			Repeated modes and modes that are inconsistent with the pn_amplitude_order are removed.
			If mode_array is None, choose all available GW modes.
			- Default: [[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[3,3],[4,0],[4,2],[4,4]]

		-----------  Matter effects parameters for waveform generation -----------

		q1 : float
			quadrupole parameter of companion 1 (see arXiv:1801.08542) - Default: 1
		q2 : float
			quadrupole parameter of companion 2 - Default: 1
		o1 : float
			octupole parameter of companion 1 (see arXiv:1411.4118, where it is called $\lambda_1$) - Default: 1
		o2 : float
			octupole parameter of companion 2 - Default: 1
		Lambda2_1: float
			Dimensionless mass quadrupolar tidal deformability of companion 1 - Default: 0
		Lambda2_2: float
			Dimensionless mass quadrupolar tidal deformability of companion 2 - Default: 0
		Lambda3_1: float
			Dimensionless mass octupolar tidal deformability of companion 1 - Default: 0
		Lambda3_2: float
			Dimensionless mass octupolar tidal deformability of companion 2 - Default: 0
		Sigma2_1: float
			Dimensionless current quadrupolar tidal deformability of companion 1 - Default: 0
		Sigma2_2: float
			Dimensionless current quadrupolar tidal deformability of companion 2 - Default: 0
		Lambda23_1: float
			Dimensionless rotational magnetic octupole-induced mass quadrupolar tidal deformability of companion 1 - Default: 0
		Lambda23_2: float
			Dimensionless rotational magnetic octupole-induced mass quadrupolar tidal deformability of companion 2 - Default: 0
		Lambda32_1: float
			Dimensionless rotational magnetic quadrupole-induced mass octupolar tidal deformability of companion 1 - Default: 0
		Lambda32_2: float
			Dimensionless rotational magnetic quadrupole-induced mass octupolar tidal deformability of companion 2 - Default: 0
		Sigma23_1: float
			Dimensionless rotational electric octupole-induced current quadrupolar tidal deformability of companion 1 - Default: 0
		Sigma23_2: float
			Dimensionless rotational electric octupole-induced current quadrupolar tidal deformability of companion 2 - Default: 0
		Sigma32_1: float
			Dimensionless rotational electric quadrupole-induced current octupolar tidal deformability of companion 1 - Default: 0
		Sigma32_2: float
			Dimensionless rotational electric quadrupole-induced current octupolar tidal deformability of companion 2 - Default: 0
		NS_quasi_universal_relations: bool
			If True and tidal effects are active (pn_tidal_order>=10 or -1), for each companion with Lambda2_i>0 the matter parameters q_i, o_i,
			Lambda3_i and Sigma2_i that are not explicitly passed are computed from Lambda2_i with neutron_star_quasi_universal_relations
			(assuming an irrotational fluid), which outside their range of validity 2.3<=Lambda2_i<=1e4 are evaluated at its closest edge.
			Explicitly passed values take precedence, and companions with Lambda2_i=0 are treated as black holes - Default: True

		----------- Optional parameters for solving and computing stuff -----------

		pn_phase_order: int
			Twice the Post-Newtonian order to use in the non-spinning part of the phasing (i.e. pn_phase_order=n corresponds to the (n/2)PN order).
			pn_phase_order=-1 selects the maximum pn order available (=9) - Default: 9
		pn_spin_order: int
			Twice the Post-Newtonian order to use in the spinning part of the phasing (i.e. pn_spin_order=n corresponds to the (n/2)PN order).
			pn_spin_order=-1 selects the maximum pn order available (=8) - Default: 8
		pn_amplitude_order: int
			Twice the Post-Newtonian order to use in the amplitudes of the waveform (i.e. pn_amplitude_order=n corresponds to the (n/2)PN order).
			pn_amplitude_order=-1 selects the maximum pn order available (=2) - Default: 2
		pn_tidal_order: int
			Twice the Post-Newtonian order to use in the tidal part of the phasing (i.e. pn_tidal_order=n corresponds to the (n/2)PN order).
			Tidal effects start at pn_tidal_order=10 and pn_tidal_order=-1 selects the maximum pn order available (=15) - Default: 0
		horizon_absorption: bool
			Flag to choose whether to take into account horizon absorption effects. Requires pn_spin_order>=5 (HA enters at 2.5PN); it has no effect otherwise - Default: True
		Amplitude_tol: float
			Tolerance in time-domain amplitude. It will control how many Fourier modes are taken into account - Default: 1e-4
		Amplitude_pmax: int
			Maximum eccentric harmonic index |p| considered when selecting Fourier modes (modes with p in [-Amplitude_pmax, Amplitude_pmax] are candidates) - Default: 100
		harmonic_array: array_like of shape (N,3) or None
			Array containing the (l, m, n) harmonics to compute (throught the whole waveform).
			If m is negative, the harmonic label in the mode by mode output is transformed by doing (l, m, n)->(l, -m, -n).
			If None, harmonics are chosen as a function of time by the model to satisfy Amplitude_tol - Default: None
		DJ2_tol : float
			Tolerance in J**2 estimate when setting initial conditions - Default: 1e-10
		RR_sol_rtol: float or array-like, shape (8,)
			Relative tolerance when integrating ODEs.
			If array, relative tolerances on [y, e2, l, dl, DJ2, bpsip, phiz0, zeta0]
			- Default: [1e-10, 1e-10, 1e-12, 1e-12, 1e-10, 1e-12, 1e-12, 1e-12]
		RR_sol_atol: float or array-like, shape (8,)
			Absolute tolerance when integrating ODEs.
			If array, absolute tolerances on [y, e2, l, dl, DJ2, bpsip, phiz0, zeta0]
			- Default: [1e-12, 1e-12,  1e-8,  1e-8, 1e-12,  1e-8,  1e-6,  1e-6]
		Series_Reversion_Order: int
			Order up to which we perform series reversion when computing interpolant of stationary times - Default: 5
		Interpolate_Amplitudes: bool
			Choose whether or not to interpolate the amplitudes to speed up waveform evaluation - Default: True
		Interp_points_per_prec_cycle: int
			Number of points per precession cycle used to interpolate the precession amplitudes - Default: 40
		SPA_Frequency_rtol: float
			Minimum accepted value of (f(t_SPA) - f)/f when solving for t_SPA - Default: 1e-12
		SUA_kmax: int
			Maximum order kmax to compute the constants a_{k,kmax} (Eq.(127-128) of arXiv:2106.10291) that appear in the Shifted Uniform Asymptotics (SUA) method. - Default: 1
		"""
		#dictionary with default params
		params = {'eccentricity': 0,
		          'spin1x': 0,
		          'spin1y': 0,
		          'spin1z': 0,
		          'spin2x': 0,
		          'spin2y': 0,
		          'spin2z': 0,
		          'distance': 100,
		          'inclination': 0,
		          'f22_start': 20,
		          'f22_ref': None,
		          'f22_end': None,
		          'max_duration': None,
		          'phase': 0,
		          'mean_anomaly': 0,
		          'mode_array': [[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[3,3],[4,0],[4,2],[4,4]],
		          'q1': 1, 'q2': 1, 'o1': 1, 'o2': 1,
		          'Lambda2_1': 0, 'Lambda2_2': 0, 'Lambda3_1': 0, 'Lambda3_2': 0, 'Sigma2_1': 0, 'Sigma2_2': 0,
		          'Lambda23_1': 0, 'Lambda23_2': 0, 'Lambda32_1': 0, 'Lambda32_2': 0, 'Sigma23_1': 0, 'Sigma23_2': 0, 'Sigma32_1': 0, 'Sigma32_2': 0,
		          'NS_quasi_universal_relations': True,
		          'pn_phase_order': 9,
		          'pn_spin_order': 8,
		          'pn_amplitude_order': 2,
		          'pn_tidal_order': 0,
		          'horizon_absorption': True,
		          'Amplitude_tol': 1e-4,
		          'Amplitude_pmax': 100,
		          'harmonic_array': None,
		          'DJ2_tol': 1e-10,
		          'RR_sol_rtol': [1e-10, 1e-10, 1e-12, 1e-12, 1e-10, 1e-12, 1e-12, 1e-12],
		          'RR_sol_atol': [1e-12, 1e-12,  1e-8,  1e-8, 1e-12,  1e-8,  1e-6,  1e-6],
		          'Series_Reversion_Order': 5,
		          'Interpolate_Amplitudes': True,
		          'Interp_points_per_prec_cycle': 40,
		          'SPA_Frequency_rtol': 1e-12,
		          'SUA_kmax': 1,
		         }
		
		#validate the input parameters and merge them with the defaults (maps deprecated *_start keys, warns on typos / out-of-range values, raises on invalid masses or eccentricity)
		params = self._validate_parameters(parameters, params)

		#save parameters
		self.params = params
		
		#extract things from the parameter dictionary
		#we convert the masses from Msun to seconds
		self.m1 = t_sun_s*params['mass1']
		self.m2 = t_sun_s*params['mass2']
		self.e_ref = params['eccentricity']
		#Extract the dimensionless component spins (S_i/mu_i^2 = s_i/mu_i)
		self.spin0_1 = np.array([params['spin1x'], params['spin1y'], params['spin1z']])
		self.spin0_2 = np.array([params['spin2x'], params['spin2y'], params['spin2z']])
		self.q1, self.q2 = params['q1'], params['q2']
		self.o1, self.o2 = params['o1'], params['o2']
		self.Lambda2_1,  self.Lambda2_2  =  params['Lambda2_1'],  params['Lambda2_2']
		self.Lambda3_1,  self.Lambda3_2  =  params['Lambda3_1'],  params['Lambda3_2']
		self.Sigma2_1,   self.Sigma2_2   =   params['Sigma2_1'],   params['Sigma2_2']
		self.Lambda23_1, self.Lambda23_2 = params['Lambda23_1'], params['Lambda23_2']
		self.Lambda32_1, self.Lambda32_2 = params['Lambda32_1'], params['Lambda32_2']
		self.Sigma23_1,  self.Sigma23_2  =  params['Sigma23_1'],  params['Sigma23_2']
		self.Sigma32_1,  self.Sigma32_2  =  params['Sigma32_1'],  params['Sigma32_2']
		#convert the input luminosity distance from Mpc to s
		self.dL = Mpc_s*params['distance']
		self.inclination = params['inclination']
		#obtain initial, reference, and final orbital frequencies from initial and final 22 mode GW frequencies (f_orb = 0.5*f22)
		self.f0_orb = 0.5*params['f22_start']
		if params['f22_ref'] is None: self.fref_orb = self.f0_orb
		else: self.fref_orb = 0.5*params['f22_ref']
		if params['f22_end'] is None: self.ff_orb = None
		else: self.ff_orb = 0.5*params['f22_end']
		self.phi_ref = params['phase']
		self.phi_e_ref = params['mean_anomaly']
		if params['mode_array'] is None: params['mode_array'] = [[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[3,3],[4,0],[4,2],[4,4]]
		self.mode_array = clean_mode_array(params['mode_array'], pn_amplitude_order=params['pn_amplitude_order'])
		self.harmonic_array, self.mode_array = process_harmonic_array(params['harmonic_array'], self.mode_array, pn_amplitude_order=params['pn_amplitude_order'])
		
		#if m2>m1, flip everything
		if self.m2>self.m1:
			self.phi_ref = self.phi_ref + np.pi #flip orbital phase (r -> -r under relabeling). Mean anomaly phi_e_ref is unchanged (radial phase from periastron)
			#relabeling reverses \hat{n} and thus the x and y axes of the source frame, so flip the in-plane spins, before the swap since it applies to both
			self.spin0_1[:2] = -self.spin0_1[:2]
			self.spin0_2[:2] = -self.spin0_2[:2]
			#swap all per-component attributes; any new per-component attribute has to be added to this list
			for attr_1, attr_2 in [('m1','m2'), ('spin0_1','spin0_2'), ('q1','q2'), ('o1','o2'),
			                       ('Lambda2_1','Lambda2_2'), ('Lambda3_1','Lambda3_2'), ('Sigma2_1','Sigma2_2'),
			                       ('Lambda23_1','Lambda23_2'), ('Lambda32_1','Lambda32_2'), ('Sigma23_1','Sigma23_2'), ('Sigma32_1','Sigma32_2')]:
				val_1, val_2 = getattr(self, attr_1), getattr(self, attr_2)
				setattr(self, attr_1, val_2)
				setattr(self, attr_2, val_1)
		
		#compute initial conditions for RK, in the following, v=[y, e2, l, dl, DJ2, bpsip, phiz0, zeta0]
		#also obtain the effective (possibly clamped) reference frequency, the 0PN squared eccentricity estimate at f22_start and the clamping flag
		self.v_ini, self.yf, self.MSA, self.cos_theta_JN, self.sin_theta_JN, self.phi_JN, self.gamma_pol, self.fref_orb_eff, self.e2_0_est, self.ref_clamped = initial_conditions_for_RR_eqs(self.f0_orb, self.fref_orb, self.ff_orb, self.e_ref, self.m1, self.m2, self.spin0_1, self.spin0_2, self.inclination, self.phi_ref, self.phi_e_ref, DJ2_tol=params['DJ2_tol'], pn_spin_order=params['pn_spin_order'])

		#initialize class to compute PN derivatives
		self.PN_derivatives = pyEFPE_PN_derivatives(self.m1, self.m2, self.MSA.s2_1, self.MSA.s2_2, q1=self.q1, q2=self.q2, o1=self.o1, o2=self.o2,
		  Lambda2_1=self.Lambda2_1, Lambda2_2=self.Lambda2_2, Lambda3_1=self.Lambda3_1, Lambda3_2=self.Lambda3_2, Sigma2_1=self.Sigma2_1, Sigma2_2=self.Sigma2_2,
		  Lambda23_1=self.Lambda23_1, Lambda23_2=self.Lambda23_2, Lambda32_1=self.Lambda32_1, Lambda32_2=self.Lambda32_2,
		  Sigma23_1=self.Sigma23_1, Sigma23_2=self.Sigma23_2, Sigma32_1=self.Sigma32_1, Sigma32_2=self.Sigma32_2,
		  pn_phase_order=params['pn_phase_order'], pn_spin_order=params['pn_spin_order'], pn_tidal_order=params['pn_tidal_order'], horizon_absorption=params['horizon_absorption'])
		
		#initialize class to compute Wigner D matrices
		self.Wigner = WignerD(self.mode_array)

		#list of spin -2 spherical harmonics _{-2}Y_{l,m'}
		l_array      = np.unique(self.mode_array[:,0])
		self.m2_Ylmp = compute_m2_Ylm(self.cos_theta_JN, self.phi_JN, l_array=l_array, sin_theta=self.sin_theta_JN)
		#convert to dictionary where the keys are the values of l
		self.m2_Ylmp = {l: self.m2_Ylmp[il] for il, l in enumerate(l_array)}
		#rotate the polarization basis from the J frame to the LAL one, h_+ - i h_\times -> exp(-2i\gamma_{pol})(h_+ - i h_\times) (see initial_conditions_for_RR_eqs)
		c2g, s2g = np.cos(2*self.gamma_pol), np.sin(2*self.gamma_pol)
		#loop over modes to compute the projector into polarizations of each
		self.Apc_projs = []
		for (l, m) in self.mode_array:
			
			#compute also (-1)^{l + m' + m} conj(Y_{l -m'}), which will be used to compute polarizations
			m2_Ylmp_mod = np.conj(self.m2_Ylmp[l][::-1])
			#apply (-1)^{m' + m + l} using that at i=0 -> m'=-l
			if (m%2)==0: m2_Ylmp_mod[1::2] = -m2_Ylmp_mod[1::2]
			else       : m2_Ylmp_mod[::2]  = -m2_Ylmp_mod[::2]

			#compute 0.5*[1,-1j]*(_{-2}Y_{l,m'} \pm (-1)^{m' + m + l} conj(Y^{l -m'})) to proyect h^{l m'} GW modes into [hp, hc] polarizations
			Ap_proj =   0.5*(self.m2_Ylmp[l] + m2_Ylmp_mod)
			Ac_proj = -0.5j*(self.m2_Ylmp[l] - m2_Ylmp_mod) #change the sign of hc to go to LAL convention
			#h_+ and h_\times are linear in these projectors with real coefficients, so rotating the projectors rotates the polarizations
			self.Apc_projs.append(np.transpose([c2g*Ap_proj - s2g*Ac_proj, s2g*Ap_proj + c2g*Ac_proj]))
		
		#Compute constant part of h0 from Eq.(20) of 2402.06804, i.e. we want to compute  4\sqrt{\pi/5} M \nu/d_L
		self.h0_pref  = compute_h0_pref(self.m1, self.m2, self.dL)
		
		#compute the solution of v(t)=[y, e2, l, dl, DJ2, bpsip, phiz0, zeta0] from Eqs.(101-109) of 2106.10291
		self.sol      = solve_ivp_RR_eqs_t(self.v_ini, self.PN_derivatives, self.MSA, self.f0_orb, self.fref_orb_eff, self.yf, self.e2_0_est, self.ref_clamped,
		                              rtol=params['RR_sol_rtol'], atol=params['RR_sol_atol'], max_duration=params['max_duration'])
		
		#compute the SUA constants a_{k,k_max} by solving a system similar to Eq.(127-128) of arXiv:2106.10291
		self.ak_SUA = compute_ak_SUA(params['SUA_kmax'])

		#################### Computation of the necessary modes ####################

		#compute y, e2 and DJ2 at the nodes of the Runge-Kutta solution
		ys, e2s, DJ2s = self.sol(self.sol.all_ts, idxs=[0, 1, 4])
		e2s = np.maximum(e2s, 0)
		
		#update MSA to compute precesion average value of dchi
		self.MSA.update(ys, DJ2s)

		#if a harmonic_array was provided, have its harmonics necessary at all nodes
		if self.harmonic_array is not None:
		
			#mark the (l,m,p) harmonics of harmonic_array as necessary at all nodes
			index_map = {tuple(mode): i for i, mode in enumerate(self.mode_array)}
			mode_idxs = [index_map[tuple(mode)] for mode in self.harmonic_array[:,:2]]
			ps_nodes = np.unique(self.harmonic_array[:,2])
			needed = np.zeros((len(ys), len(self.mode_array), len(ps_nodes)), dtype=bool)
			needed[:, mode_idxs, np.searchsorted(ps_nodes, self.harmonic_array[:,2])] = True

			#compute the Fourier modes of these ps at the nodes, with shape (len(sol.all_ts), len(mode_array), len(ps_nodes))
			Nlm_p_nodes = np.swapaxes(analytical_Nlm_p(np.broadcast_to(ps_nodes, (len(ys), len(ps_nodes))), e2s[:,None], ys[:,None], self.MSA.nu, self.MSA.dmu, dchi=self.MSA.dchi_prec_avg[:,None], mode_array=self.mode_array, pn_amplitude_order=params['pn_amplitude_order']), 0, 1)

		#Otherwise, find the necessary modes at each node of the Runge-Kutta solution
		else:

			#the range of p needed is largest at the start, where the eccentricity is largest, so find the necessary modes there among |p|<=Amplitude_pmax
			ps_start, needed_start, _ = Fourier_modes_needed(e2s[:1], ys[:1], self.MSA.nu, self.MSA.dmu, dchi=self.MSA.dchi_prec_avg[:1], tol=params['Amplitude_tol'], pmin=-params['Amplitude_pmax'], pmax=params['Amplitude_pmax'], mode_array=self.mode_array, pn_amplitude_order=params['pn_amplitude_order'])
			ps_start = ps_start[np.any(needed_start[0], axis=0)]
			pmin = -1 + min(np.amin(ps_start), np.amin(self.mode_array[:,1]))
			pmax =  1 + max(np.amax(ps_start), np.amax(self.mode_array[:,1]))

			#find the necessary modes at every node in this range of p, keeping the Fourier modes to interpolate them
			ps_nodes, needed, Nlm_p_nodes = Fourier_modes_needed(e2s, ys, self.MSA.nu, self.MSA.dmu, dchi=self.MSA.dchi_prec_avg, tol=params['Amplitude_tol'], pmin=pmin, pmax=pmax, mode_array=self.mode_array, pn_amplitude_order=params['pn_amplitude_order'])

		#a mode is necessary in a segment of the interpolant if it is necessary at either of its nodes
		seg_needed = needed[:-1] | needed[1:]
		self.mode_interp_idx, self.necessary_multipole_idxs, idxs_ps = np.nonzero(seg_needed)
		self.necessary_ps = ps_nodes[idxs_ps]

		#save stuff as numpy int64 arrays (required by my_cgroup_idxs_by_vals)
		self.necessary_multipole_idxs = np.asarray(self.necessary_multipole_idxs, dtype=np.int64)
		self.necessary_ps = np.asarray(self.necessary_ps, dtype=np.int64)
		self.mode_interp_idx  = np.asarray(self.mode_interp_idx, dtype=np.int64)

		#group the interpolants by (l,m) mode, keeping only the modes that have some, and sort those of each mode by p and then by RK segment,
		#so that the interpolants of each harmonic are contiguous and in time order
		self.interp_idxs_by_mode = {im: im_idxs[np.lexsort((self.mode_interp_idx[im_idxs], self.necessary_ps[im_idxs]))] for im, im_idxs in enumerate(my_cgroup_idxs_by_vals(self.necessary_multipole_idxs)) if (len(im_idxs)>0)}

		############### Interpolation of the phases and stationary times ###############

		#interpolate the phases of the harmonics and the stationary times t(f), which are used in the frequency domain
		self.interpolate_stationary_times(seg_needed)

		################################# Amplitudes #################################
		
		#if amplitudes are going to be interpolated, set it up
		if params['Interpolate_Amplitudes']:
			#set up the interpolation of precesion amplitudes
			self.interpolate_Apc_prec()
			#set up the interpolation of Fourier Mode Amplitudes from their values at the nodes
			self.interpolate_Nlm_p(ps_nodes, Nlm_p_nodes, seg_needed, (1 - e2s)*np.square(ys))
			self.compute_Nlm_p = self.compute_Nlm_p_interpolated
		#otherwise, use exact amplitudes
		else:
			self.compute_Nlm_p = self.compute_Nlm_p_exact

	#validate the user-provided parameter dictionary and merge it with the defaults: map deprecated *_start keys, warn on unrecognised keys and check physical ranges
	#returns the merged parameter dictionary
	@staticmethod
	def _validate_parameters(parameters, params):

		#map the deprecated *_start keys to the new keys they correspond to
		legacy_keys = {'e_start': 'eccentricity', 'phi_start': 'phase', 'mean_anomaly_start': 'mean_anomaly'}
		parameters = dict(parameters)
		for old_key, new_key in legacy_keys.items():
			if old_key in parameters:
				if new_key in parameters: raise ValueError("Both '%s' and its deprecated alias '%s' were passed, use only '%s'."%(new_key, old_key, new_key))
				warnings.warn("pyEFPE parameter '%s' is deprecated, its value will be used as '%s'; pass '%s' directly in the future."%(old_key, new_key, new_key), DeprecationWarning, stacklevel=3)
				parameters[new_key] = parameters.pop(old_key)

		#the set of recognised parameter keys (the defaults plus mass1/mass2, which have no default)
		valid_keys = set(params) | {'mass1', 'mass2'}

		#warn about unrecognised parameter keys (likely typos), which would otherwise be silently ignored
		unknown_keys = set(parameters) - valid_keys
		if unknown_keys: warnings.warn("Ignoring unrecognised pyEFPE parameter(s) %s (possible typo); they have no effect."%(sorted(unknown_keys)), UserWarning, stacklevel=3)

		#update default parameters with input parameters
		params.update(parameters)

		#tidal terms enter the phasing only at pn_tidal_order>=10, with pn_tidal_order=-1 selecting the maximum order available
		tides_active = (params['pn_tidal_order']>=10) or (params['pn_tidal_order']==-1)

		#if tidal effects are active, fill the matter parameters that were not explicitly given from Lambda2_i using neutron star quasi-universal relations
		if params['NS_quasi_universal_relations'] and tides_active:
			for i in ('1', '2'):
				if params['Lambda2_'+i]>0:
					qur = neutron_star_quasi_universal_relations(params['Lambda2_'+i], companion=i)
					for key in ('q'+i, 'o'+i, 'Lambda3_'+i, 'Sigma2_'+i):
						if key not in parameters: params[key] = qur[key]

		#masses must be positive and the reference eccentricity in [0, 1)
		if (params['mass1']<=0) or (params['mass2']<=0): raise ValueError("mass1 and mass2 must be positive (got mass1=%s, mass2=%s)."%(params['mass1'], params['mass2']))
		if not (0<=params['eccentricity']<1): raise ValueError("eccentricity must be in [0, 1) (got eccentricity=%s)."%(params['eccentricity']))

		#checks on the reference frequency, if given
		if params['f22_ref'] is not None:
			if params['f22_ref']<=0: raise ValueError("f22_ref must be positive (got f22_ref=%s)."%(params['f22_ref']))
			if params['f22_ref']<params['f22_start']:
				warnings.warn("f22_ref=%s is below f22_start=%s; the reference state will be evolved forward to f22_start before starting waveform generation."%(params['f22_ref'], params['f22_start']), UserWarning, stacklevel=3)

		#warn if either dimensionless spin magnitude exceeds the Kerr bound |chi|<=1
		chi1_sq = params['spin1x']**2 + params['spin1y']**2 + params['spin1z']**2
		chi2_sq = params['spin2x']**2 + params['spin2y']**2 + params['spin2z']**2
		if (chi1_sq>1) or (chi2_sq>1): warnings.warn("Dimensionless spin magnitude exceeds the Kerr bound |chi|<=1 (|chi1|=%.3f, |chi2|=%.3f)."%(chi1_sq**0.5, chi2_sq**0.5), UserWarning, stacklevel=3)

		#warn if tidal deformabilities are provided but fully ignored (tidal terms switch on only at pn_tidal_order>=10)
		if (not tides_active) and ((params['Lambda2_1']!=0) or (params['Lambda2_2']!=0)):
			warnings.warn("Nonzero tidal deformabilities were provided but pn_tidal_order<10, so tidal effects are ignored. Set pn_tidal_order>=10 (or -1) to include them.", UserWarning, stacklevel=3)

		#horizon absorption enters at 2.5PN (needs pn_spin_order>=5) and assumes black-hole components
		if params['horizon_absorption']:
			if (0<=params['pn_spin_order']<5):
				warnings.warn("horizon_absorption=True has no effect when pn_spin_order<5 (HA enters at 2.5PN).", UserWarning, stacklevel=3)
			elif tides_active and ((params['Lambda2_1']!=0) or (params['Lambda2_2']!=0)):
				warnings.warn("horizon_absorption=True applies black-hole horizon flux to a component with nonzero tidal Lambda2.", UserWarning, stacklevel=3)

		#return the merged parameter dictionary
		return params

	#method to resolve the time grid of the time-domain waveform methods from either an array of times or a time spacing delta_t
	#returns the full time array, the indexes of the times inside the simulated range, the corresponding valid times,
	#the index of the first valid time of each RK segment and \lambda and \delta\lambda at the valid times
	def _resolve_time_grid(self, times, delta_t):

		#if no time-array is given, create it
		if times is None:
			if delta_t is None: raise ValueError("To compute time-domain waveform, please give either an array of times or a time spacing delta_t")
			#make an equally spaced array for all available times
			times = np.arange(self.sol.all_ts[0], self.sol.all_ts[-1], delta_t)
			#by construction, all times are valid
			i_valid = np.arange(len(times))
			valid_times = times
		else:
			#make sure it is a numpy array
			times = np.asarray(times)
			#find valid times (i.e. where the system has been simulated)
			i_valid = np.nonzero((times>=self.sol.all_ts[0]) & (times<=self.sol.all_ts[-1]))[0]
			valid_times = times[i_valid]
			#the valid times are assigned to RK segments using a sorted search, so they have to be sorted
			if np.any(valid_times[1:]<valid_times[:-1]): raise ValueError("The array of times has to be sorted")

		#index of the first valid time of each RK segment, with the valid times at t_end in the last one
		i_seg = np.searchsorted(valid_times, self.sol.all_ts, side='left')
		i_seg[-1] = len(valid_times)

		#compute \lambda and \delta\lambda at the valid times
		valid_l, valid_dl = self.sol(valid_times, idxs=[2,3])

		return times, i_valid, valid_times, i_seg, valid_l, valid_dl

	#generator over the (l,m) modes with valid times, given the index i_seg of the first valid time of each RK segment, yielding for each its index im, its interpolants
	#(sorted by p and then by RK segment), l, m and the range i0 <= i < i1 of its valid times, from the first to the last RK segment of its interpolants
	def _valid_times_by_mode(self, i_seg):

		#loop over the (l,m) modes with interpolants
		for im, im_idxs in self.interp_idxs_by_mode.items():

			#range of valid times of this mode, from the first to the last RK segment of its interpolants
			segs = self.mode_interp_idx[im_idxs]
			i0, i1 = i_seg[np.amin(segs)], i_seg[np.amax(segs)+1]

			#yield it if there are valid times in this range
			if (i1>i0): yield im, im_idxs, *self.mode_array[im], i0, i1

	#generator over the harmonics p of a (l,m) mode, given its interpolants im_idxs (sorted by p and then by RK segment) and the index i_seg of the first valid time
	#of each RK segment, yielding p and, for its valid times, their indexes and the interpolant each of them is in (the harmonics without valid times are skipped)
	def _valid_times_by_harmonic(self, i_seg, im_idxs):

		#compute the p of the interpolants of this mode
		ps = self.necessary_ps[im_idxs]

		#loop over p, whose interpolants are the slices j0 <= j < j1 of equal p (sorted by RK segment)
		for j0, j1 in equal_value_slices(ps):

			#the valid times of RK segment n have indexes i_seg[n] <= i < i_seg[n+1], so concatenate these ranges for the RK segments of the interpolants of this harmonic
			segs = self.mode_interp_idx[im_idxs[j0:j1]]
			t_idxs, interp_idxs = concatenated_ranges(i_seg[segs], i_seg[segs+1], im_idxs[j0:j1])

			#yield them if this harmonic has valid times
			if len(t_idxs)>0: yield ps[j0], t_idxs, interp_idxs

	#method to interpolate, in the RK segments where each harmonic is necessary (seg_needed), its phase p\lambda + (m - p)\delta\lambda and the first two derivatives,
	#and from them the stationary times t(\omega) and the tables used to refine them with Newton-Raphson, which are used in the frequency domain
	def interpolate_stationary_times(self, seg_needed):

		#compute m for each mode
		mraws = self.mode_array[self.necessary_multipole_idxs,1]

		#make sure that the phase p\lambda + (m - p)\delta\lambda is positive by doing [p,m]->[-p,-m]
		ms = np.where(self.necessary_ps>=0, mraws, -mraws)
		pabs = np.abs(self.necessary_ps)
		
		#compute the interpolant of the phase of each mode: p\lambda + (m - p)\delta\lambda
		ms_pabs = ms - pabs

		#compute the interpolants of phase and the first two derivatives
		self.mode_phases_y0 = []
		self.mode_phases_Qs = []
		for der in range(3):
			#compute constant part for each mode
			self.mode_phases_y0.append(pabs*self.sol.ys[der][self.mode_interp_idx,2] + ms_pabs*self.sol.ys[der][self.mode_interp_idx,3])
			#compute polynomial part for each mode
			self.mode_phases_Qs.append(pabs[:,np.newaxis]*self.sol.Qs[der][self.mode_interp_idx,2] + ms_pabs[:,np.newaxis]*self.sol.Qs[der][self.mode_interp_idx,3])

		#put the initial and final frequencies (\omega=2*pi*f) of the time interpolant in arrays
		self.ts_interp_w0 = self.mode_phases_y0[1].copy()
		self.ts_interp_wf = self.ts_interp_w0 + np.sum(self.mode_phases_Qs[1], axis=-1)

		#the evolution starts at the orbital frequency f0_orb, so the harmonics start at p*2*pi*f0_orb + (m - p)*D(delta lambda), without the round-off of D(lambda)
		i_start = (self.mode_interp_idx==0)
		self.ts_interp_w0[i_start] = 2*np.pi*(pabs[i_start]*self.f0_orb) + ms_pabs[i_start]*self.sol.ys[1][0,3]

		#set wf of each interpolant to w0 of the next one of the same mode, so that round-off does not make a frequency at the boundary count twice or not at all
		#for this, find the index of each (segment, mode, p) with seg_needed in the arrays of necessary modes, and the modes necessary in consecutive segments
		entry_idxs = np.cumsum(seg_needed).reshape(seg_needed.shape) - 1
		consecutive = seg_needed[:-1] & seg_needed[1:]
		self.ts_interp_wf[entry_idxs[:-1][consecutive]] = self.ts_interp_w0[entry_idxs[1:][consecutive]]

		#compute the matrix of the interpolant for stationary time t(f)
		self.ts_interp_Q = series_reversion(self.mode_phases_Qs[1], order=self.params['Series_Reversion_Order'])

		#compute the step h of the RK segment of each interpolant, which converts x = (t - t_n)/h into a time
		self.hs_mode_interp = self.sol.hs[self.mode_interp_idx]

		#compute the coefficients of the polynomials d\omega/dx = h d\omega/dt, used in the Newton-Raphson iterations
		self.dw_dxs_Q = self.mode_phases_Qs[2]*self.hs_mode_interp[:,None]
		self.dw_dxs_y = self.mode_phases_y0[2]*self.hs_mode_interp

	#function to compute the stationary times, SPA phases and SPA time scales of the pairs of indexes f_idxs of the angular frequencies ws and interp_idxs of the interpolants (see Eq.(46) of arXiv:1801.08542)
	def stationary_times(self, ws, f_idxs, interp_idxs, rtol=1e-12, max_iter=3):

		#we will need the ws at the f_idxs
		ws = ws[f_idxs]

		#compute the x = (t - t0)/h of the t interpolant, measuring omega from the value of its polynomial at x=0
		dws = ws - self.mode_phases_y0[1][interp_idxs]
		xs = poly_eval_from_Q_y(dws, self.ts_interp_Q, rows=interp_idxs)
		
		#perform iterations of Newton-Rhapson until desired tolerance is reached
		idxs_update = np.ones(len(xs), dtype=bool)
		for iNewt in range(max_iter):

			#if there are no points to update, break the loop
			if not np.any(idxs_update): break
			
			#Select required indices
			interp_idxs_u = interp_idxs[idxs_update]
			x_u = xs[idxs_update]

			#compute the approximate \omega
			dws_x = poly_eval_from_Q_y(x_u, self.mode_phases_Qs[1], rows=interp_idxs_u)

			#compute the approximate d\omega/dx
			dw_dxs = poly_eval_from_Q_y(x_u, self.dw_dxs_Q, y=self.dw_dxs_y, rows=interp_idxs_u)
			
			#compute difference between target \omega and \omega(x)
			delta_ws = dws[idxs_update] - dws_x
			
			#compute the updated value of x using Newton-Rhapson
			xs[idxs_update] += delta_ws/dw_dxs

			#find the indexes that are above tolerance and have to be updated for next iteration
			idxs_update[idxs_update] = (np.abs(delta_ws) > np.abs(rtol*ws[idxs_update]))
			
		#now compute the corresponding stationary times
		t_SPA = self.sol.ts[self.mode_interp_idx[interp_idxs]] + self.hs_mode_interp[interp_idxs]*xs
		
		#compute the stationary phase psi_SPA
		psi_SPA = poly_eval_from_Q_y(xs, self.mode_phases_Qs[0], y=self.mode_phases_y0[0], rows=interp_idxs)

		#compute SPA time scale T_SPA
		T_SPA = poly_eval_from_Q_y(xs, self.mode_phases_Qs[2], y=self.mode_phases_y0[2], rows=interp_idxs)
		
		#we remove points where \ddot{\psi} vanishes or becomes negative
		#something fancier along the lines of 2102.02713 could be done
		idxs_ddpsi_pos = (T_SPA>0)
		if not np.all(idxs_ddpsi_pos):
			ws          = ws[idxs_ddpsi_pos]
			f_idxs      = f_idxs[idxs_ddpsi_pos]
			interp_idxs = interp_idxs[idxs_ddpsi_pos]
			t_SPA       = t_SPA[idxs_ddpsi_pos]
			psi_SPA     = psi_SPA[idxs_ddpsi_pos]
			T_SPA       = T_SPA[idxs_ddpsi_pos]
		
		#now compute actual T_SPA
		T_SPA = 1/np.sqrt(T_SPA)

		#take into account that \psi_s = 2 \pi f t_s - \phi(t_s) - pi/4
		psi_SPA = ws*t_SPA - psi_SPA - 0.25*np.pi

		#return all the SPA related things that will be needed in the future
		return f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA

	#function to compute Euler angles
	def compute_Euler_angles(self, times):

		#for exactly aligned spins there is no precession and the J frame is the L frame
		if self.MSA.no_precession:
			return np.zeros_like(times), np.zeros_like(times), np.ones_like(times)
		#otherwise compute the full Euler angles
		else:

			#compute the average Euler angles, y and DJ2 at the input times
			y, DJ2, bpsip, phiz, zeta = self.sol(times, idxs=[0,4,5,6,7])

			#compute precession Euler angles
			self.MSA.update(y, DJ2)
			dphiz, dzeta, costhL = self.MSA.precession_Euler_angles(bpsip)
			phiz += dphiz
			zeta += dzeta

			return phiz, zeta, costhL
	
	#function to compute exact precession amplitudes \mathsf{A}^{+,\times}_{l,m}
	def compute_Apc_prec_exact(self, times, im):

		#compute the Euler angles at the input times
		phiz, zeta, costhL = self.compute_Euler_angles(times)

		#update Wigner matrix computer with those angles
		self.Wigner.update_angles(phiz, costhL, zeta)

		#project the Wigner D-Matrix at the input times
		Apc_prec_exact = np.tensordot(self.Wigner.D(*self.mode_array[im]), self.Apc_projs[im], axes=(0, 0))

		#clear the Euler angles from the Wigner matrix computer to save memory
		self.Wigner.clear_angles()

		return Apc_prec_exact
		
	#method to interpolate the precession amplitudes \mathsf{A}^{+,\times}_{l,m} = h_0 \sum_{m'=-l}^{l} \mathsf{P}^{+,\times}_{l,m,m'}(\Theta, \Phi)  D^l_{m'm}(\phi_z,\theta_L,\zeta), where
	#\mathsf{P}^{+}_{l,m,m'} = \frac{1}{2}\left[{}_{-2}Y^{l m'} + (-1)^{l + m + m'} ({}_{-2}Y^{l -m'})^{*}\right]
	#\mathsf{P}^{\times}_{l,m,m'} = \frac{\rmi}{2}\left[ {}_{-2}Y^{l m'} - (-1)^{l + m + m'} ({}_{-2}Y^{l -m'})^{*}\right]
	#The projectors \mathsf{P} are rotated by gamma_pol in __init__, so \mathsf{A}^{+,\times} is expressed in the LAL polarization basis
	def interpolate_Apc_prec(self, ):

		#compute the step in (bpsip+phiz) for precession amplitude interpolation (a precesion cycle is a change of pi in bpsip or in phiz).
		self.dEuler_interp = np.pi/(1 + self.params['Interp_points_per_prec_cycle'])

		#invert the (bpsip + |phiz|)(t) polynomial series (phiz can be decreasing when \vec{J}\cdot\vec{L}<0)
		Euler_Qs = self.sol.Qs[0][:,5] + np.sign(self.sol.Qs[0][:,6,[0]])*self.sol.Qs[0][:,6]
		t_dEuler_Qs = series_reversion(Euler_Qs, order=self.params['Series_Reversion_Order'])
		
		#compute how much (bpsip + phiz) varies in each interpolation region
		Delta_Euler = np.sum(Euler_Qs, axis=-1)

		#put the points of each interpolant where (bpsip + phiz) has increased from its start by n_steps*dEuler_interp < Delta_Euler (always taking the first point, to be as safe as possible), and find the interpolant of each
		n_steps, idxs_dEuler = concatenated_ranges(np.zeros(len(Delta_Euler), dtype=int), np.ceil(Delta_Euler/self.dEuler_interp).astype(int))
		dEuler = n_steps*self.dEuler_interp
		
		#compute the interpolation times corresponding to the (dbpsip + dphiz)
		prec_interp_xs = np.einsum('ij,ji->i',t_dEuler_Qs[idxs_dEuler], power_range(dEuler, t_dEuler_Qs.shape[-1]))
		#if x>=1, it is outside it's interpolation region and we neglect it
		idxs_xs_l_1 = (prec_interp_xs<1)
		idxs_dEuler = idxs_dEuler[idxs_xs_l_1]
		#reconstruct time from x
		self.prec_interp_ts = self.sol.ts[idxs_dEuler] + self.sol.hs[idxs_dEuler]*prec_interp_xs[idxs_xs_l_1]

		#Add the final time to the interpolation times for precession
		self.prec_interp_ts = np.append(self.prec_interp_ts, self.sol.all_ts[-1])

		#take only the strictly increasing times
		self.prec_interp_ts = np.unique(self.prec_interp_ts)

		#compute the Euler angles at the interpolation times
		phiz, zeta, costhL = self.compute_Euler_angles(self.prec_interp_ts)

		#update Wigner matrix computer with those angles
		self.Wigner.update_angles(phiz, costhL, zeta)

		#Interpolate the precession amplitudes with m>=0, the ones with m<0 can be obtained from \mathsf{A}^{+,\times}_{l,-m} = (-1)^l conj(\mathsf{A}^{+,\times}_{l, m})
		self.Apc_prec_cspline = []
		for im, mode in enumerate(self.mode_array):

			#if the mode is used, interpolate it for all available times. The time range for each could be taylored, taking into account SUA time-shifts.
			if im in self.interp_idxs_by_mode:
				#compute precession amplitude for this mode
				Apc_prec_interp_im = np.tensordot(self.Wigner.D(*mode), self.Apc_projs[im], axes=(0, 0))
				#compute a cubic spline for this mode
				self.Apc_prec_cspline.append(CubicSpline(self.prec_interp_ts, Apc_prec_interp_im, axis=0))
			else:
				self.Apc_prec_cspline.append(None)

		#clear the Euler angles from the Wigner matrix computer to save memory
		self.Wigner.clear_angles()

	#function to compute Apc_prec for a given multipole index and time
	def raw_Apc_prec_im(self, times, im, m_neg_idxs):
	
		#compute the amplitudes with interpolated or exact formulas
		if self.params['Interpolate_Amplitudes']:
			Apc_prec_im = self.Apc_prec_cspline[im](times)
		else:
			Apc_prec_im = self.compute_Apc_prec_exact(times, im)

		#for modes with negative m, use that \mathsf{A}^{+,\times}_{l,-m} = (-1)^l conj(\mathsf{A}^{+,\times}_{l, m})
		if len(m_neg_idxs)>0:
			Apc_prec_im[m_neg_idxs] = apply_negative_m_symmetry(Apc_prec_im[m_neg_idxs], self.mode_array[im,0])

		return Apc_prec_im

	#function to compute the exact Fourier Mode Amplitudes
	def compute_Nlm_p_exact(self, times, interp_idxs):
		
		#extract the modes being requested
		multipole_idxs = self.necessary_multipole_idxs[interp_idxs]
		ps = self.necessary_ps[interp_idxs]

		#Find where p is negative
		p_neg_idxs = (ps < 0)

		#compute y, e2 and DJ2 at the input times
		ys, e2s, DJ2s = self.sol(times, idxs=[0, 1, 4])
		e2s = np.maximum(e2s, 0)
		
		#update MSA to compute precesion average value of dchi
		self.MSA.update(ys, DJ2s)
		
		#loop over multipole modes, grouping the requested points by mode index
		Nlm_p = np.zeros(len(e2s), dtype=np.complex128)
		for i_lm, lm_idxs in enumerate(my_cgroup_idxs_by_vals(multipole_idxs)):

			#if necessary, compute the mode amplitudes for this mode
			if len(lm_idxs)>0:
				mode = self.mode_array[i_lm]
				Nlm_p[lm_idxs] = analytical_Nlm_p(ps[lm_idxs], e2s[lm_idxs], ys[lm_idxs], self.MSA.nu, self.MSA.dmu, dchi=self.MSA.dchi_prec_avg[lm_idxs], mode_array=[mode], pn_amplitude_order=self.params['pn_amplitude_order'])[0]

				#Negative p modes are actually negative m modes, and N^{l -m}_p = (-1)^l (N^{l m}_{-p})^{*}
				m_neg_idxs = lm_idxs[p_neg_idxs[lm_idxs]]
				if len(m_neg_idxs)>0:
					Nlm_p[m_neg_idxs] = apply_negative_m_symmetry(Nlm_p[m_neg_idxs], mode[0])

		#Add the factor (M\omega)^{2/3} = (1-e^2)*y^2, and return the Fourier mode amplitudes
		return (1 - e2s)*np.square(ys)*Nlm_p
		
	#method to interpolate Fourier mode amplitudes from their values Nlm_p_nodes, of shape (len(sol.all_ts), len(mode_array), len(ps)), at the nodes of the Runge-Kutta solution, in the segments where seg_needed is True
	def interpolate_Nlm_p(self, ps, Nlm_p_nodes, seg_needed, omega_factor):

		#find the (l,m,p) modes that are necessary in some segment, and extract their values at the nodes, applying the (M\omega)^{2/3} = (1-e^2)*y^2 factor
		used = np.any(seg_needed, axis=0)
		Nlm_p = omega_factor[:,None]*Nlm_p_nodes[:, used]

		#Negative p modes are actually negative m modes, and N^{l -m}_p = (-1)^l (N^{l m}_{-p})^{*}
		lm_idxs, p_idxs = np.nonzero(used)
		for i_lmp in np.nonzero(ps[p_idxs]<0)[0]:
			Nlm_p[:,i_lmp] = apply_negative_m_symmetry(Nlm_p[:,i_lmp], self.mode_array[lm_idxs[i_lmp],0])

		#compute the cubic spline through the nodes as a polynomial in t - t_n in each segment, and keep the segments where each mode is necessary
		Nlm_p_y0, Nlm_p_Q = construct_CubicSpline_polynomial(self.sol.all_ts, Nlm_p)
		self.Nlm_p_y0 = Nlm_p_y0[seg_needed[:,used]]
		self.Nlm_p_Q = Nlm_p_Q[seg_needed[:,used]]

	#function to compute the interpolated Fourier mode amplitudes
	def compute_Nlm_p_interpolated(self, times, interp_idxs):

		#evaluate the polynomials at t - t_n of the input times
		return poly_eval_from_Q_y(times - self.sol.ts[self.mode_interp_idx[interp_idxs]], self.Nlm_p_Q, y=self.Nlm_p_y0, rows=interp_idxs)

	#function to compute the amplitudes using the SUA for the (l,m) mode im, at its stationary times in the interpolants interp_idxs with SPA time scales T_SPA
	def SUA_Amplitudes(self, times, im, interp_idxs, T_SPA):

		#find the points that correspond to negative m modes, which are those with p<0
		m_neg = (self.necessary_ps[interp_idxs] < 0)

		#compute the times for which the stencil points are in range and therefore we can do SUA, and the others, where we do SPA
		can_SUA = ((times - self.params['SUA_kmax']*T_SPA) >= self.sol.all_ts[0]) & ((times + self.params['SUA_kmax']*T_SPA) <= self.sol.all_ts[-1])
		iSUA = np.nonzero(can_SUA)[0]
		iSPA = np.nonzero(~can_SUA)[0]

		#initialize the amplitudes, and where SUA times are out of range, do SPA with the raw Apc amplitudes
		Apc_SUA_im = np.empty((len(times), 2), dtype=np.complex128)
		Apc_SUA_im[iSPA] = self.raw_Apc_prec_im(times[iSPA], im, np.nonzero(m_neg[iSPA])[0])

		#select the times, SPA time scales and negative m points of the SUA points
		times_SUA = times[iSUA]
		T_SPA_SUA = T_SPA[iSUA]
		m_neg_idxs_SUA = np.nonzero(m_neg[iSUA])[0]

		#initialize SUA Amplitudes with value at central stencil point
		A_SUA = self.ak_SUA[0]*self.raw_Apc_prec_im(times_SUA, im, m_neg_idxs_SUA)

		#Add the values at the other stencil points
		for k_SUA in range(1, 1 + self.params['SUA_kmax']):
			
			#Compute raw Amplitude at symetric stencil points, multiply them by SUA weight and add to total
			A_SUA += self.ak_SUA[k_SUA]*(self.raw_Apc_prec_im(times_SUA + k_SUA*T_SPA_SUA, im, m_neg_idxs_SUA) + self.raw_Apc_prec_im(times_SUA - k_SUA*T_SPA_SUA, im, m_neg_idxs_SUA))

		#put the SUA amplitudes at their points, and free the arrays of the SUA points
		Apc_SUA_im[iSUA] = A_SUA
		del A_SUA, times_SUA, T_SPA_SUA

		#multiply in place by the Fourier mode amplitudes. We do not SUA these since from Eqs.(18,19,34) of 1408.5158, they are 1.5PN order corrections, while Wigner-SUA are 0.5PN
		Apc_SUA_im *= self.compute_Nlm_p(times, interp_idxs)[:,np.newaxis]

		return Apc_SUA_im

	#generator over the (l,m) modes with stationary times at a sorted input array of frequencies, yielding for each its index im and, for its pairs (frequency, interpolant)
	#sorted by p, the indexes of the frequencies and interpolants, the stationary times, SPA phases, SPA time scales and SUA amplitudes (see Eq.(46) of arXiv:1801.08542)
	def _stationary_points_by_mode(self, freqs):

		#compute the omega associated with these frequencies, which have to be sorted to search for the frequencies of each interpolant
		ws = 2*np.pi*np.asarray(freqs, dtype=float)
		if np.any(np.isnan(ws)): raise ValueError("Input array of frequencies cannot contain NaNs")
		if np.any(ws[1:] < ws[:-1]): raise ValueError("Input array of frequencies has to be sorted")

		#the frequencies whose stationary times are in an interpolant are those in its interval [w0, wf), so find the index of the first frequency >= w0 and of the first one >= wf
		i_0, i_f = np.searchsorted(ws, self.ts_interp_w0, side='left'), np.searchsorted(ws, self.ts_interp_wf, side='left')

		#handle the case where there are no stationary times, warning the caller of generate_waveform or generate_modes
		if np.all(i_f <= i_0): warnings.warn("Waveform has no stationary times for params=%s and freqs=%s"%(self.params, freqs), UserWarning, stacklevel=3)

		#loop over the (l,m) modes with interpolants, which are sorted by p
		for im, im_idxs in self.interp_idxs_by_mode.items():

			#find the pairs (frequency, interpolant) of this mode, concatenating the ranges of frequencies of its interpolants, and skip it if there are none
			f_idxs, interp_idxs = concatenated_ranges(i_0[im_idxs], i_f[im_idxs], im_idxs)
			if len(f_idxs)==0: continue

			#compute the stationary times, SPA phases and SPA time scales of the pairs, skipping this mode if no pair is left
			f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA = self.stationary_times(ws, f_idxs, interp_idxs, rtol=self.params['SPA_Frequency_rtol'])
			if len(f_idxs)==0: continue

			#yield them with the SUA amplitudes at the stationary times
			yield im, f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA, self.SUA_Amplitudes(t_SPA, im, interp_idxs, T_SPA)

			#drop this generator's references to the arrays of this mode, so that they can be freed before the next mode is computed
			del f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA

	#function to compute the waveform h_{+,\times} polarizations given an input array of frequencies (see Eq.(46) of arXiv:1801.08542)
	def generate_waveform(self, freqs):
		"""
		Compute the frequency-domain gravitational-wave polarizations [h_+(f), h_x(f)] using the SUA approximation.

		This implements Eq. (46) of arXiv:1801.08542.

		The Fourier convention is h(f) = int h(t) exp(-2 pi i f t) dt, with t=0 at coalescence as in the time domain, and only positive frequencies are populated.

		Parameters
		----------
		freqs : array-like
			Sorted array of frequencies at which to evaluate the waveform.

		Returns
		-------
		waveform : ndarray of shape (2, len(freqs))
			Complex frequency-domain waveform:
			- waveform[0, :] : plus polarization h_+(f)
			- waveform[1, :] : cross polarization h_x(f)
			If, for a given frequency, no stationary time within the simulated time [t_start, t_end] is found, the waveform at that frequency is zero.

		Raises
		------
		ValueError
			If `freqs` is not sorted or contains NaNs.
		"""
		#collect the frequency indexes and the waveform at the stationary times of each (l,m) mode
		f_idxs_modes, waveform_ts_modes = [], []
		for im, f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA, A_SUA in self._stationary_points_by_mode(freqs):

			#compute waveform at each stationary time = T*exp(1j*\psi)*ASUA, with the SPA factor T*exp(1j*\psi) (Eq.(46c) of 1801.08542)
			f_idxs_modes.append(f_idxs)
			waveform_ts_modes.append((T_SPA*(np.cos(psi_SPA) + 1j*np.sin(psi_SPA)))[:,np.newaxis]*A_SUA)

			#free the arrays of this mode before computing the next one
			del interp_idxs, t_SPA, psi_SPA, T_SPA, A_SUA

		#initialize array to store result of adding terms corresponding to the same frequency
		waveform = np.zeros((2, len(freqs)), dtype=np.complex128)

		#handle the case where there are no stationary times
		if len(f_idxs_modes)==0: return waveform

		#concatenate the frequency indexes of all modes
		f_idxs = np.concatenate(f_idxs_modes)
		del f_idxs_modes

		#add values of the waveform corresponding to the same frequency together. Since np.bincount only takes real 1D weights, concatenate the real and imaginary parts
		#of each polarization of all modes, transpose to have correct shape (2, frequencies) and conjugate to use standard Fourier transform definition
		for iw in range(len(waveform)):
			waveform.real[iw] =  np.bincount(f_idxs, weights=np.concatenate([waveform_ts.real[:,iw] for waveform_ts in waveform_ts_modes]), minlength=len(freqs))
			waveform.imag[iw] = -np.bincount(f_idxs, weights=np.concatenate([waveform_ts.imag[:,iw] for waveform_ts in waveform_ts_modes]), minlength=len(freqs))

		#now return the result, multiplying by the h0 prefactor and the \sqrt{2\pi} coming from the SPA
		return (((2*np.pi)**0.5)*self.h0_pref)*waveform

	#function to compute the modes h_{l,m,n}(f) given an input array of frequencies
	def generate_modes(self, freqs, return_waveform_pieces=False):
		r"""
		Compute the frequency-domain (l, m, n) waveform modes (see Eq.(18) of 2502.03929).
		Note that in the code, `n` is called `p`.

		For each mode (l,m,n) mode, quantities are evaluated at a given subset of input frequencies. The modes included at each frequency are controlled by the requested `Amplitude_tol` (see Sec.IID of 2502.03929).

		Parameters
		----------
		freqs : array-like
			Sorted array of frequencies at which to evaluate the waveform.
		return_waveform_pieces : bool, optional
			If True, include intermediate quantities used to construct each mode polarization. - Default: False
		Returns
		-------
		result : dict
			Dictionary with structure:

			{
			'freqs': freqs,  # Input array of frequencies
			'modes': {
				(l, m, n): { # l, m, n values for this mode
				'freq_idxs': ndarray of int of shape (N_mode, )
					Indices into `freqs` where this mode contributes.
				'polarizations': ndarray of shape (2, N_mode)
					Complex waveform polarization values [h_{+,l,m,n}(f), h_{x,l,m,n}(f)] for this mode.
				# Only if return_waveform_pieces=True:
				't_SPA': ndarray of shape (N_mode,)
					Stationary times t0_{l,m,n}(f) for this mode (See Eq.(104) of 2502.03929)
				'T_SPA': ndarray of shape (N_mode,)
					SPA time-scale T0_{l,m,n}(f) for this mode (See Eq.(106) of 2502.03929)
				'psi_SPA': ndarray of shape (N_mode,)
					SPA phase psi_{l,m,n}(f) = 2 pi f t0_{l,m,n}(f) - \phi_{l,m,n}(t0_{l,m,n}(f)) - pi/4 for this mode (See Eq.(107) of 2502.03929)
				'A_SUA': ndarray of shape (N_mode,2)
					SUA amplitude \mathcal{A}^\mathrm{SUA}_{l,m,n}(f) for this mode (See Eq.(18) and Eq.(109) of 2502.03929).
					The first (second) column contains the amplitude for the plus (cross) polarization expressed in the LAL polarization basis.
				},
				}
			}

		Raises
		------
		ValueError
			If `freqs` is not sorted or contains NaNs.
		"""

		#initialize dictionary to store the result
		result = {'freqs': freqs, 'modes': {}}

		#loop over the (l,m) modes with stationary times, whose pairs (frequency, interpolant) are sorted by p
		for im, f_idxs, interp_idxs, t_SPA, psi_SPA, T_SPA, A_SUA in self._stationary_points_by_mode(freqs):

			#compute waveform at each stationary time = T*exp(1j*\psi)*ASUA (Eq.(46) of 1801.08542), multiplied by the prefactor and conjugated to use standard Fourier transform definition
			waveform_ts = (((2*np.pi)**0.5)*self.h0_pref)*np.conj((T_SPA*(np.cos(psi_SPA) + 1j*np.sin(psi_SPA)))[:,np.newaxis]*A_SUA)

			#extract l and m
			l, m = self.mode_array[im]
			
			#compute the ps corresponding to the pairs of this mode, which are sorted by p
			ps = self.necessary_ps[interp_idxs]

			#loop over p modes, whose pairs are the slices i0 <= i < i1 of equal p
			for i0, i1 in equal_value_slices(ps):

				#extract p and define label for this mode
				p = ps[i0]
				if p<0: mode_label = (l, -m, -p)
				else:   mode_label = (l,  m,  p)

				#store (sorted) frequency indices corresponding to this mode and waveform polarizations in result dictionary
				result['modes'][mode_label] = {'freq_idxs': f_idxs[i0:i1], 'polarizations': np.transpose(waveform_ts[i0:i1])}

				#If required, store extra waveform pieces in dictionary
				if return_waveform_pieces:
					result['modes'][mode_label].update({'t_SPA': t_SPA[i0:i1], 'T_SPA': T_SPA[i0:i1], 'psi_SPA': psi_SPA[i0:i1], 'A_SUA': A_SUA[i0:i1]})

			#free the arrays of this mode that are not in the result before computing the next one
			del interp_idxs, t_SPA, psi_SPA, T_SPA, A_SUA


		#return the result dictionary
		return result

	#method that returns start time of the waveform
	def return_start_time(self,):
		return self.sol.all_ts[0]

	#method that returns end time of the waveform
	def return_end_time(self,):
		return self.sol.all_ts[-1]

	#Function to compute the time domain waveform polarizations h_{+,\times}(t) given an input array of times (or a time spacing)
	#The harmonics of each (l,m) mode are added before multiplying them by its precession amplitudes, which do not depend on p
	def generate_tdomain_waveform(self, times=None, delta_t=None, return_time_array=False):
		"""
		Compute the time-domain gravitational-wave polarizations h_+(t), h_x(t).

		The waveform is reconstructed by summing contributions from all Fourier modes, evaluated directly in the time domain. (see Eq.(18) of 2502.03929)

		Parameters
		----------
		times : array-like, optional
			Sorted array of times at which to evaluate the waveform.
			If None, a uniform grid is generated using `delta_t`. - Default: None
		delta_t : float, optional
			Time step used to generate a uniform time array if `times` is None. - Default: None
		return_time_array : bool, optional
			If True, also return the time array used in the computation. - Default: False

		Returns
		-------
		waveform : ndarray of shape (2, len(times))
			Real time-domain waveform:
			- waveform[0, :] : h_+(t)
			- waveform[1, :] : h_x(t)
			The waveform is 0 outside the simulated domain [t_start, t_end]

		times : ndarray, optional
			Time array used in the computation. Returned only if `return_time_array=True`.

		Raises
		------
		ValueError
			If neither `times` nor `delta_t` is provided, or if `times` is not sorted.
		"""
		
		#resolve the time grid from the input times or delta_t, with the first valid time of each RK segment and \lambda, \delta\lambda at the valid times
		times, i_valid, valid_times, i_seg, valid_l, valid_dl = self._resolve_time_grid(times, delta_t)

		#initialize the waveform at the valid times
		waveform_valid = np.zeros((2, len(valid_times)))

		#loop over the (l,m) modes with valid times, with their interpolants (sorted by p) and the range i0 <= i < i1 of their valid times
		for im, im_idxs, l, m, i0, i1 in self._valid_times_by_mode(i_seg):

			#initialize the sum over p of the harmonics N^{l m}_p e^{-i(p\lambda + (m - p)\delta\lambda)} of this mode
			harmonics_im = np.zeros(i1-i0, dtype=np.complex128)

			#loop over the harmonics p of this mode with valid times, with their indexes and the interpolant each of them is in
			for p, t_idxs, interp_idxs in self._valid_times_by_harmonic(i_seg, im_idxs):

				#compute the Fourier mode amplitudes
				Nlm_p = self.compute_Nlm_p(valid_times[t_idxs], interp_idxs)

				#negative p modes store N^{l -m}_{-p} = (-1)^l (N^{l m}_p)^{*}, so apply this symmetry again to recover N^{l m}_p
				if p<0: Nlm_p = apply_negative_m_symmetry(Nlm_p, l)

				#compute the phase of this harmonic = p\lambda + (m - p)\delta\lambda
				phi_t = p*valid_l[t_idxs] + (m - p)*valid_dl[t_idxs]

				#add N^{l m}_p e^{-i\phi} to the sum of the harmonics of this mode
				harmonics_im[t_idxs-i0] += Nlm_p*(np.cos(phi_t) - 1j*np.sin(phi_t))

			#compute the precession amplitudes of this mode in its range of valid times, which do not depend on p
			Apc_prec_im = self.raw_Apc_prec_im(valid_times[i0:i1], im, np.array([]))

			#add the waveform of this mode h(t) = Re(A(t)*\sum_p N_p(t) e^{-i\phi_p(t)}), transposing to have shape (2, times)
			waveform_valid[:,i0:i1] += np.transpose(Apc_prec_im.real*harmonics_im.real[:,None] - Apc_prec_im.imag*harmonics_im.imag[:,None])

		#initialize the waveform at all times, which is 0 outside the simulated domain
		waveform = np.zeros((2, len(times)))

		#put the waveform at the valid times, multiplying by the 2*h0 prefactor
		waveform[:,i_valid] = (2*self.h0_pref)*waveform_valid

		#if requested, return polarizations and time array
		if return_time_array:
			return waveform, times
		#otherwise, return just the polarizations
		else:
			return waveform

	#Function to compute the time domain waveform modes h_{l,m,n}(t) given an input array of times (or a time spacing)
	def generate_tdomain_modes(self, times=None, delta_t=None, return_waveform_pieces=False):
		r"""
		Compute the time-domain (l, m, n) waveform modes (see Eq.(18) of 2502.03929).
		Note that in the code, `n` is called `p`.

		For each mode (l,m,n) mode, quantities are evaluated at a given subset of input times. The modes included at each time are controlled by the requested `Amplitude_tol` (see Sec.IID of 2502.03929).

		Parameters
		----------
		times : array-like, optional
			Sorted array of times at which to evaluate the waveform.
			If None, a uniform grid is generated using `delta_t`. - Default: None
		delta_t : float, optional
			Time step used to generate a uniform time array if `times` is None. - Default: None
		return_waveform_pieces : bool, optional
			If True, include intermediate quantities used to construct each mode polarization, as well as phase derivatives. - Default: False

		Returns
		-------
		result : dict
			Dictionary with structure:

		{
		'times': times, # Input array of times (or array constructed from delta_t)
		'modes': {
			(l, m, n): {
			'time_idxs': ndarray of int of shape (N_mode, )
				Indices into `times` where this mode contributes.
			'polarizations': ndarray of shape (2, N_mode)
				Real waveform values [h_{+,l,m,n}(t), h_{x,l,m,n}(t)] for this mode
			# Only if return_waveform_pieces=True:
			'Apc_prec': ndarray of shape (N_mode, 2)
				Precession amplitudes \mathsf{A}^{+,x}_{l,m}(t) for this mode (See Eq.(14) of 2502.03929)
				The first (second) column contains the amplitude for the plus (cross) polarization expressed in the LAL polarization basis
			'Nlm_p': ndarray of shape (N_mode,)
				Fourier mode amplitudes N^{l m}_n for this mode (See Eq.(18,19) of 2502.03929. Note that we use the convention of 2507.00169)
			'phase': ndarray of shape (N_mode,)
				Phase phi_{n,m}(t) = n\lambda(t) + (m-n)\delta\lambda(t) for this mode (See Eq.(18) of 2502.03929)
			'omega': ndarray of shape (N_mode,)
				Instantaneous frequency \omega_{n m} = d(phi_{n,m})/dt for this mode
			'DomegaDt': ndarray of shape (N_mode,)
				Time derivative of the frequency d\omega_{n m}/dt for this mode.
			},
			}
		}

		Raises
		------
		ValueError
			If neither `times` nor `delta_t` is provided, or if `times` is not sorted.
		"""
		
		#resolve the time grid from the input times or delta_t, with the first valid time of each RK segment and \lambda, \delta\lambda at the valid times
		times, i_valid, valid_times, i_seg, valid_l, valid_dl = self._resolve_time_grid(times, delta_t)

		#initialize dictionary to store the result
		result = {'times': times, 'modes': {}}
		
		#if required, compute also the first and second derivatives of the phase
		if return_waveform_pieces:
			valid_DlDt  , valid_DdlDt   = self.sol(valid_times, derivative=1, idxs=[2,3])
			valid_DDlDt2, valid_DDdlDt2 = self.sol(valid_times, derivative=2, idxs=[2,3])

		#loop over the (l,m) modes with valid times, with their interpolants (sorted by p) and the range i0 <= i < i1 of their valid times
		for im, im_idxs, l, m, i0, i1 in self._valid_times_by_mode(i_seg):

			#compute the precession amplitudes for this mode in its range of valid times
			Apc_prec_im = self.raw_Apc_prec_im(valid_times[i0:i1], im, np.array([]))

			#loop over the harmonics p of this mode with valid times, with their (sorted) indexes and the interpolant each of them is in
			for p, t_idxs_ip, interp_idxs_ip in self._valid_times_by_harmonic(i_seg, im_idxs):

				#Compute the precession amplitudes corresponding to this mode
				Apc_prec_ip = Apc_prec_im[t_idxs_ip-i0]
				
				#compute the phase of this mode = p\lambda + (m - p)\delta\lambda
				phi_t = p*valid_l[t_idxs_ip] + (m - p)*valid_dl[t_idxs_ip]

				#handle when p is negative
				if p<0:
		
					#make sure the phase is positive doing [p,m]->[-p,-m]
					phi_t = -phi_t
					
					#for modes with negative m, use that \mathsf{A}^{+,\times}_{l,-m} = (-1)^l conj(\mathsf{A}^{+,\times}_{l, m})
					Apc_prec_ip = apply_negative_m_symmetry(Apc_prec_ip, self.mode_array[im,0])

					#define label for this mode
					mode_label = (l, -m, -p)
				else:
					mode_label = (l,  m,  p)

				#compute Fourier mode amplitudes for this mode
				Nlm_p = self.compute_Nlm_p(valid_times[t_idxs_ip], interp_idxs_ip)
				
				#compute time domain Amplitudes
				Amps = Apc_prec_ip*Nlm_p[:,None]
				
				#Compute the polarizations for this mode
				waveform_ts = (2*self.h0_pref)*(Amps.real*(np.cos(phi_t)[:,None]) + Amps.imag*(np.sin(phi_t)[:,None]))

				#store (sorted) time indices corresponding to this mode and waveform polarizations in result dictionary
				result['modes'][mode_label] = {'time_idxs': i_valid[t_idxs_ip], 'polarizations': np.transpose(waveform_ts)}

				#If required, store extra waveform pieces in dictionary
				if return_waveform_pieces:
					#compute the first and second derivatives of the phase
					omega    = p*valid_DlDt[t_idxs_ip]   + (m - p)*valid_DdlDt[t_idxs_ip]
					DomegaDt = p*valid_DDlDt2[t_idxs_ip] + (m - p)*valid_DDdlDt2[t_idxs_ip]
					#handle when p is negative, doing [p,m]->[-p,-m]
					if p<0: omega, DomegaDt = -omega, -DomegaDt
					#add stuff to dictionary that will be returned
					result['modes'][mode_label].update({'Apc_prec': Apc_prec_ip, 'Nlm_p': Nlm_p, 'phase': phi_t, 'omega': omega, 'DomegaDt': DomegaDt})

		#return result dictionary
		return result

