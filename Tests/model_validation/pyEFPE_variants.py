"""
Variants of the pyEFPEHM model of this checkout, built from a label, e.g. get_model('pyEFPEHM_no_RRST')(params).

A variant is a pyEFPE subclass whose PN derivatives and MSA classes (and optionally other module globals) are replaced
while the model is constructed, which is when pyEFPE solves the ODE and builds the MSA object that it keeps.
Labels are 'pyEFPEHM_<physics change>', and 'pyEFPEHM' is the model of this checkout. To add a variant:
	- coefficients: subclass pyEFPE_PN_derivatives and overwrite them after super().__init__ (dqS, dqA, s2iS, s2iA are local there)
	- terms of Dy_De2_Dl_Ddl: override it and add the difference to the result of super()
	- MSA: subclass MultipleScaleAnalysis and set MSA_class
	- functions called while the model is built: set patches = {(module that calls it, name): replacement}
	- anything computed after construction: override the pyEFPE method
and add it to MODELS.
It also has the leading-order dephasings between two pyEFPEHM versions used by the model validation scripts.
"""

import types
import importlib
import contextlib
import numpy as np
from pyEFPEHM import pyEFPE, pyEFPE_PN_derivatives, MultipleScaleAnalysis
from pyEFPEHM.utils import mass_params_from_m1_m2
from pyEFPEHM.utils.constants import t_sun_s

#modules whose globals pyEFPE looks up while it is built: EFPE for the PN derivatives class and functions for the MSA class
EFPE = importlib.import_module('pyEFPEHM.waveform.EFPE')
functions = importlib.import_module('pyEFPEHM.waveform.functions')

#replace module globals, given as {(module, name): value}, restoring them on exit
@contextlib.contextmanager
def patched(patches):
	originals = {key: getattr(*key) for key in patches}
	try:
		for (module, name), value in patches.items(): setattr(module, name, value)
		yield
	finally:
		for (module, name), value in originals.items(): setattr(module, name, value)

#pyEFPE built with the given PN derivatives and MSA classes, and with the module globals in patches replaced
class pyEFPE_variant(pyEFPE):

	PN_derivatives_class = pyEFPE_PN_derivatives
	MSA_class = MultipleScaleAnalysis
	patches = {}

	def __init__(self, parameters):

		with patched({(EFPE, 'pyEFPE_PN_derivatives'): self.PN_derivatives_class, (functions, 'MultipleScaleAnalysis'): self.MSA_class, **self.patches}):
			super().__init__(parameters)

		#fail if pyEFPEHM no longer looks these classes up as globals of these modules
		if (type(self.PN_derivatives) is not self.PN_derivatives_class) or (type(self.MSA) is not self.MSA_class):
			raise RuntimeError("%s was not built with its PN derivatives and MSA classes"%(type(self).__name__))

#PN derivatives without the radiation-reaction spin torque of 1705.07938 in a4SS and b4SS. With X = 2(s2_1 + s2_2) - chi_eff^2 - dchi^2 - s_perp^2
#(zero for aligned spins), the torque adds -(1/3)(1 + 3e^2 + (3/8)e^4)X to Dy/(nu y^13) and -(2/3)(1 - e^2)(1 + 3e^2 + (3/8)e^4)X to De2/(nu y^12)
class PN_derivatives_no_RRST(pyEFPE_PN_derivatives):

	def __init__(self, m1, m2, s2_1, s2_2, **kwargs):
		super().__init__(m1, m2, s2_1, s2_2, **kwargs)
		self.s2iS = s2_1 + s2_2

	def Dy_De2_Dl_Ddl(self, y, e2, chi_eff, dchi, chi_eff2, chi_effdchi, dchi2, sperp2):
		Dy, De2, Dl, Ddl = super().Dy_De2_Dl_Ddl(y, e2, chi_eff, dchi, chi_eff2, chi_effdchi, dchi2, sperp2)
		if (self.pn_max_order>=4) and (self.pn_spin_order>=4):
			fX = (1 + e2*(3 + 0.375*e2))*(2*self.s2iS - chi_eff2 - dchi2 - sperp2)
			Dy  += (1./3.)*self.nu*(y**13)*fX
			De2 += (2./3.)*self.nu*(y**12)*(1 - e2)*fX
		return Dy, De2, Dl, Ddl

class pyEFPE_no_RRST(pyEFPE_variant):
	PN_derivatives_class = PN_derivatives_no_RRST

#models by label
MODELS = {'pyEFPEHM'        : pyEFPE,
          'pyEFPEHM_no_RRST': pyEFPE_no_RRST,
         }

#model class with a given label
def get_model(label):
	if label not in MODELS: raise KeyError("Unknown pyEFPEHM model '%s', the available ones are %s"%(label, list(MODELS)))
	return MODELS[label]

#module-like object whose pyEFPE is the model with a given label, for scripts that take pyEFPE modules
def pyEFPE_module(label):
	return types.SimpleNamespace(__name__=label, pyEFPE=get_model(label))

#leading-order dephasings between two pyEFPEHM versions given their parameters p_pyEFPE, at y or at the final PN parameter if y is None

#function to compute the dephasing due to horizon absortion
def horizon_absorption_dphasing(p_pyEFPE, y=None, e2=0):

	#compute mass related things
	m1, m2 = t_sun_s*p_pyEFPE['mass1'], t_sun_s*p_pyEFPE['mass2']
	M, mu1, mu2, nu, dmu = mass_params_from_m1_m2(m1, m2)

	#compute reduced spins
	s1_vec = mu1*np.array([p_pyEFPE['spin1x'], p_pyEFPE['spin1y'], p_pyEFPE['spin1z']])
	s2_vec = mu2*np.array([p_pyEFPE['spin2x'], p_pyEFPE['spin2y'], p_pyEFPE['spin2z']])

	#compute spin scalars
	chi_eff = s1_vec[2] + s2_vec[2]
	dchi    = s1_vec[2] - s2_vec[2]
	s2_1    = np.sum(np.square(s1_vec))
	s2_2    = np.sum(np.square(s2_vec))

	#compute spin factor of horizon absortion term
	kHA = (dmu + (9./8.)*(s2_1 - s2_2))*dchi + chi_eff*(1 - 2*nu + (9./8.)*(s2_1 + s2_2) + (45./16.)*dchi*dchi + (15./16.)*chi_eff*chi_eff)

	#compute initial PN parameter
	e20 = p_pyEFPE['eccentricity']*p_pyEFPE['eccentricity']
	y0 = ((np.pi*M*p_pyEFPE['f22_start'])**(1/3))/np.sqrt(1 - e20)

	#if no y is given, use final PN parameter
	if y is None:
		#maximum PN parameter is at ISCO
		y = 6**-0.5
		#compute it from f22_end if given in pyEFPE
		if 'f22_end' in p_pyEFPE:
			y = min((np.pi*M*p_pyEFPE['f22_end'])**(1/3), y)

	#return expected dephasing
	return ((5./32.)**2)*(4./5.)*kHA*np.log(y/y0)/nu

#function to compute the dephasing due to radiation reaction spin-torques
def RRST_dphasing(p_pyEFPE, y=None, e2=0):

	#compute mass related things
	m1, m2 = t_sun_s*p_pyEFPE['mass1'], t_sun_s*p_pyEFPE['mass2']
	M, mu1, mu2, nu, dmu = mass_params_from_m1_m2(m1, m2)

	#compute reduced spins
	s1_vec = mu1*np.array([p_pyEFPE['spin1x'], p_pyEFPE['spin1y'], p_pyEFPE['spin1z']])
	s2_vec = mu2*np.array([p_pyEFPE['spin2x'], p_pyEFPE['spin2y'], p_pyEFPE['spin2z']])

	#compute initial PN parameter
	e20 = p_pyEFPE['eccentricity']*p_pyEFPE['eccentricity']
	y0 = ((np.pi*M*p_pyEFPE['f22_start'])**(1/3))/np.sqrt(1 - e20)

	#compute the initial precession average of |s1p - s2p|^2 = 2(s1^2 + s2^2) - chi_eff^2 - dchi^2 - sperp^2 with the MSA of pyEFPEHM, where initially DJ2 = 2*s1p.s2p
	MSA = MultipleScaleAnalysis(m1, m2, s1_vec[2], s2_vec[2], np.sum(np.square(s1_vec[:2])), np.sum(np.square(s2_vec[:2])))
	MSA.update(y0, 2*np.dot(s1_vec[:2], s2_vec[:2]))
	X = 2*(np.sum(np.square(s1_vec)) + np.sum(np.square(s2_vec))) - MSA.chi_eff2_prec_avg - MSA.dchi2_prec_avg - MSA.sperp2_prec_avg

	#if no y is given, use final PN parameter
	if y is None:
		#maximum PN parameter is at ISCO
		y = 6**-0.5
		#compute it from f22_end if given in pyEFPE
		if 'f22_end' in p_pyEFPE:
			y = min((np.pi*M*p_pyEFPE['f22_end'])**(1/3), y)

	#return expected dephasing at e0=0, from the -(1/3)*nu*y^13*X term of Dy and the e^2=(5/496)*X*y^4 that the -(2/3)*nu*y^12*X term of De2 removes
	return (25./3072.)*X*((145./124.)*(1./y0 - 1./y) - (63./4216.)*(1 - (y0/y)**(34./3.))/y0)/nu
