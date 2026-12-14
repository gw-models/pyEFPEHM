import os
import numpy as np
from scipy.interpolate import CubicSpline
import pyEFPEHM
from pyEFPEHM.waveform.functions import forb_of_y
from tqdm import tqdm

#universal constants
t_sun_s = 4.92549094831e-6  #GMsun/c**3 [s]

#####################################################################################################################################

#function to compute log(e2) at logys evolving with pyEFPEHM a binary with e2=e20 at y=exp(logys[0])
def loge2_of_logy_pyEFPE(logys, e20, q, chi1, chi2):

	#initialize pyEFPEHM. Only the orbital evolution is needed, so do not interpolate amplitudes and only compute the (2,2,2) harmonic
	wf = pyEFPEHM.pyEFPE({'mass1': 1, 'mass2': q, 'eccentricity': e20**0.5, 'f22_start': 2*forb_of_y(np.exp(logys[0]), e20, (1 + q)*t_sun_s),
	                      'spin1x': chi1[0], 'spin1y': chi1[1], 'spin1z': chi1[2], 'spin2x': chi2[0], 'spin2y': chi2[1], 'spin2z': chi2[2],
	                      'Interpolate_Amplitudes': False, 'mode_array': [[2,2]], 'harmonic_array': [[2,2,2]]})

	#sample y and e2 at 10 points per Runge-Kutta step (ts + hs overshoots the final time in the last step)
	all_ts = wf.sol.all_ts
	ts = (all_ts[:-1,None] + np.diff(all_ts)[:,None]*np.linspace(0, 1, 10, endpoint=False)[None,:]).ravel()
	y, e2 = wf.sol(np.append(ts, all_ts[-1]), idxs=[0,1])

	#interpolate log(e2) in log(y)
	return CubicSpline(np.log(y), np.log(e2))(logys)

#####################################################################################################################################

#Input parameter ranges to consider
N_tests = 10000

#range of ys to consider
logy0 = np.log(0.2)
logyf = np.log(6**-0.5)
Nys = 1000

#range of parameters to consider
loge20_min = np.log(0.01)
loge20_max = np.log(0.9)
q_min = 0.02
q_max = 1
s_max = 1

#####################################################################################################################################

#create random parameters to explore
loge20s, qs = np.random.uniform([loge20_min, q_min], [loge20_max, q_max], size=(N_tests,2)).T

#create random spins with magnitudes ~U[0, s_max] and isotropic directions, with shape (N_tests, 2, 3)
cos_ths, phs = np.random.uniform(-1, 1, size=(N_tests,2)), np.random.uniform(0, 2*np.pi, size=(N_tests,2))
sin_ths = np.sqrt(1 - cos_ths*cos_ths)
chis = np.random.uniform(0, s_max, size=(N_tests,2,1))*np.stack([sin_ths*np.cos(phs), sin_ths*np.sin(phs), cos_ths], axis=-1)

#create array of log(y) to evaluate solution in
logys = np.linspace(logy0, logyf, Nys)
#create array to strore solution
loge2s = np.zeros((N_tests, Nys))
for ip, [loge20, q, (chi1, chi2)] in enumerate(tqdm(zip(loge20s, qs, chis), total=N_tests)):

	#evolve the binary with pyEFPEHM and evaluate log(e2) in the required values of logy
	loge2s[ip] = loge2_of_logy_pyEFPE(logys, np.exp(loge20), q, chi1, chi2)

#compute e2/e02
e2s_e20s = np.exp(loge2s - loge20s[:,None])
#compute ys
ys = np.exp(logys)

#compute the leading 0PN prediction for (e/e0)^2
e2s  = np.exp(loge2s)
e20s = np.exp(loge20s)
e0_e20_0PN_leading = ((ys/ys[0])**(-19/3))[None,:]*((1 + (121/304)*e20s)**(145/121))[:,None]

#compute the 0PN prediction for (e/e0)^2
e0_e20_0PN = ((ys/ys[0])**(-19/3))[None,:]*(((1 + (121/304)*e2s)/(1 + (121/304)*e20s)[:,None])**(-145/121))

#compute ratio between exact and prediction
e2_e20_comp_0PN_leading = e2s_e20s/e0_e20_0PN_leading
e2_e20_comp_0PN = e2s_e20s/e0_e20_0PN

#compute the minimum and maximum of ratio between exact and prediction
e2_e20_comp_0PN_leading_min = np.amin(e2_e20_comp_0PN_leading, axis=0)
e2_e20_comp_0PN_leading_max = np.amax(e2_e20_comp_0PN_leading, axis=0)
e2_e20_comp_0PN_leading_median = np.median(e2_e20_comp_0PN_leading, axis=0)

e2_e20_comp_0PN_min = np.amin(e2_e20_comp_0PN, axis=0)
e2_e20_comp_0PN_max = np.amax(e2_e20_comp_0PN, axis=0)
e2_e20_comp_0PN_median = np.median(e2_e20_comp_0PN, axis=0)

#compute the minimum and maximum e2s_e20s
e2_e20_min = np.amin(e2s_e20s, axis=0)
e2_e20_max = np.amax(e2s_e20s, axis=0)
e2_e20_median = np.median(e2s_e20s, axis=0)


#make a plot
from matplotlib import pyplot as plt
import matplotlib.collections as mc
plt.rcParams.update({
	'lines.linewidth': 2.5,
        'axes.grid': False,
        'axes.labelsize': 28,
        'axes.linewidth': 1.75,
        'axes.titlesize': 32,
        'font.size': 24,
        'legend.fontsize': 24,
        'xtick.labelsize': 24,
        'ytick.labelsize': 24,
        'font.family': 'serif',
        'font.sans-serif': ['Bitstream Vera Sans'],
        'font.serif': ['Times New Roman'],
        'text.latex.preamble': r'\usepackage{amsmath} \usepackage{amssymb} \usepackage{amsfonts}',
        'text.usetex':True,
        'patch.force_edgecolor':True,
})

fig, ax = plt.subplots(figsize=(9, 7))
ax.fill_between(ys, e2_e20_comp_0PN_min, e2_e20_comp_0PN_max, alpha=0.3, label=r'$\frac{e^2}{e_0^2 \left(\frac{1 + \frac{121}{304} e^2}{1 + \frac{121}{304} e_0^2} \right)^{-145/121} \left(\frac{y}{y_0}\right)^{-19/3}}$')
ax.fill_between(ys, e2_e20_comp_0PN_leading_min, e2_e20_comp_0PN_leading_max, alpha=0.3, label=r'$\frac{e^2}{e_0^2 \left(1 + \frac{121}{304} e_0^2\right)^{145/121} \left(\frac{y}{y_0}\right)^{-19/3}}$ ')
ax.set_xlim(ys.min(), ys.max())
ax.set_xlabel(r'$y$')
ax.axhline(y=1, linewidth=1.75, color='k')
ax.legend()
fig.tight_layout()
os.makedirs('Plots', exist_ok=True)
plt.savefig('Plots/e2_decay_3PN_vs_0PN.pdf')

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(ys, e2_e20_median, label='Median')
ax.fill_between(ys, e2_e20_min, e2_e20_max, alpha=0.3, label='Min-Max')
ax.plot(ys, (ys/ys[0])**(-19/3), label=r'$(y/y_0)^{-19/3}$', color='k', linestyle='--')
ax.set_xlim(ys.min(), ys.max())
ax.set_ylabel(r'$e^2/e_0^2$')
ax.set_xlabel(r'$y$')
ax.set_yscale('log')
ax.set_xscale('log')
ax.legend()
fig.tight_layout()


plt.show()

