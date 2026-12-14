import os
os.environ.update(
    OMP_NUM_THREADS = '1',
    OPENBLAS_NUM_THREADS = '1',
    NUMEXPR_NUM_THREADS = '1',
    MKL_NUM_THREADS = '1',
)

import pyEFPEHM

import numpy as np
from pyEFPE_variants import pyEFPE_module, horizon_absorption_dphasing, RRST_dphasing
from scipy.interpolate import CubicSpline

import time
start_runtime = time.time()

#universal constants
t_sun_s = 4.92549094831e-6  #GMsun/c**3 [s]

################################################################

#store the different comparisons
comparison_info = {}

comparison_info["HorizonAbsorption"] = dict(
pyEFPE_1 = pyEFPEHM,
pyEFPE_2 = pyEFPEHM,
params_pyEFPE_1 = {'horizon_absorption': True, 'Interpolate_Amplitudes': False, 'harmonic_array':[[2,2,2]]},
update_params_pyEFPE_2 = {'horizon_absorption': False},
base_pyEFPE_params = dict(
mass1 = 10., mass2 = 1.,
spin1x=-0.2, spin1y= 0.3, spin1z=0.9,
spin2x=-0.4, spin2y=-0.4, spin2z=0.8,
mean_anomaly=4.3, inclination=np.pi/3, phase=1.2, distance=100.
),
dphase_function = horizon_absorption_dphasing,
dphase_symbol = r'$\Delta\lambda_H^\mathrm{LO}$',
dphase_expression = r"$\frac{5}{256} \frac{\tilde{\kappa}_{H,0}}{\nu} \log{\frac{y}{y_0}}$",
)

#pyEFPEHM against its variant without radiation-reaction spin torque (see pyEFPE_variants.py)
comparison_info["no_RRST"] = dict(
pyEFPE_1 = pyEFPEHM,
pyEFPE_2 = pyEFPE_module('pyEFPEHM_no_RRST'),
params_pyEFPE_1 = {'Interpolate_Amplitudes': False, 'harmonic_array':[[2,2,2]]},
update_params_pyEFPE_2 = {},
base_pyEFPE_params = dict(
mass1 = 10., mass2 = 5.,
spin1x= 0.8, spin1y= 0, spin1z=0,
spin2x=-0.8, spin2y=-0, spin2z=0,
mean_anomaly=4.3, inclination=np.pi/3, phase=1.2, distance=100.
),
dphase_function = RRST_dphasing,
dphase_symbol = r'$\Delta\lambda_\mathrm{RRST}^\mathrm{LO}$',
)

################################################################

#type of comparison
comparison_name = 'no_RRST'

#initial eccentricities to consider
e20s = np.linspace(0., 0.8, 10)
y0 = 0.02
yf = 0.2

#number of points for plots
Npoints = 10000

#folder to save the plots in
plotdir = './outdir/pyEFPE_version_comparisons/Plots'

################################################################

#extract the different pyEFPEs
pyEFPE_1 = comparison_info[comparison_name]['pyEFPE_1']
pyEFPE_2 = comparison_info[comparison_name]['pyEFPE_2']

#default parameters for pyEFPE_1 and parameters to update in pyEFPE_2
params_pyEFPE_1        = comparison_info[comparison_name]['params_pyEFPE_1']
update_params_pyEFPE_2 = comparison_info[comparison_name]['update_params_pyEFPE_2']

#parameters of the binary to compare
base_pyEFPE_params = comparison_info[comparison_name]['base_pyEFPE_params'].copy()

#function to compute dephasing and its labels
dphase_function   = comparison_info[comparison_name]['dphase_function']
dphase_expression = comparison_info[comparison_name].get('dphase_expression', None)
dphase_symbol     = comparison_info[comparison_name]['dphase_symbol']

#compute mass in seconds
M_s = (base_pyEFPE_params['mass1'] + base_pyEFPE_params['mass2'])*t_sun_s
base_pyEFPE_params['f22_end'] = (yf**3)/(np.pi*M_s)

#loop over eccentricities
Mfs, ys, Delta_l_EFPE, Delta_l_exp, Delta_l_EFPE_tphimin = [np.zeros((len(e20s), Npoints)) for _ in range(5)]
for ie, e20 in enumerate(e20s):

	#input the current eccentricity and initial frequency
	base_pyEFPE_params['eccentricity'] = e20**0.5
	base_pyEFPE_params['f22_start'] = ((np.sqrt(1 - e20)*y0)**3)/(np.pi*M_s)

	#make parameter dictionaries with base parameters
	params1 = params_pyEFPE_1.copy()
	params1.update(base_pyEFPE_params)
	params2 = params1.copy()
	params2.update(update_params_pyEFPE_2)

	#initialize waveforms
	wf1 = pyEFPE_1.pyEFPE(params1)
	wf2 = pyEFPE_2.pyEFPE(params2)

	#compute array of times for both waveforms both waveforms
	t1 = np.geomspace(wf1.sol.all_ts[0], wf1.sol.all_ts[-1], Npoints)
	t2 = np.geomspace(wf2.sol.all_ts[0], wf2.sol.all_ts[-1], Npoints)

	#compute ys and lambdas
	y1, e21, l1 = wf1.sol(t1, idxs=[0, 1, 2])
	y2, e22, l2 = wf2.sol(t2, idxs=[0, 1, 2])
	ys[ie] = y1

	#make interpolator of l2(y2)
	l2_spline = CubicSpline(y2, l2)

	#compute dephasing as a function of y
	Delta_l_EFPE[ie] = l1 - l2_spline(y1)

	#compute expected dephasing
	Delta_l_exp[ie] = dphase_function(params1, y=y1, e2=e21)

	#compute dimensionless frequency
	Mfs[ie] = (np.sqrt(1 - e21)*y1)**3/np.pi

	#do a linear fit to \lambda(f)
	m, b = np.polyfit(Mfs[ie], Delta_l_EFPE[ie], 1)
	Delta_l_EFPE_tphimin[ie] = Delta_l_EFPE[ie] - (m*Mfs[ie] + b)

################################################################

from matplotlib import pyplot as plt
import matplotlib.ticker
import matplotlib.collections as mc
plt.rcParams.update({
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
        'patch.force_edgecolor':True,})

#Formatter to label minor ticks of log plot
def minor_log_formatter(x, pos, sub_ticks=[1., 2., 3., 5., 7.]):
	exponent = np.floor(np.log10(x))
	mantissa = x*(10**-exponent)
	if np.any(np.isclose(mantissa, sub_ticks)):
		return "%s"%(x)
	else:
		return ""

#make sure directory for plots exists
if not os.path.exists(plotdir): os.makedirs(plotdir)

#make a figure of dephasing as a function of frequency for the different eccentricities
segments_EFPE = [np.column_stack([yy, Delta_l]) for (yy, Delta_l) in zip(ys, Delta_l_EFPE)]
lc_EFPE = mc.LineCollection(segments_EFPE, array=e20s, cmap='viridis', label=r'$\mathtt{pyEFPEHM}$')
segments_exp = [np.column_stack([yy, Delta_l]) for (yy, Delta_l) in zip(ys, Delta_l_exp)]
exp_label = dphase_symbol if dphase_expression is None else r'$%s = %s$'%(dphase_symbol.strip('$'), dphase_expression.strip('$'))
lc_exp  = mc.LineCollection(segments_exp, color='k', ls='--', label=exp_label)
Delta_l_diff = Delta_l_EFPE - Delta_l_exp
segments_diff = [np.column_stack([yy, Delta_l]) for (yy, Delta_l) in zip(ys, Delta_l_diff)]
lc_diff  = mc.LineCollection(segments_diff, array=e20s, cmap='viridis')
fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(10, 10), sharex=True, height_ratios=[2,1], constrained_layout=True)
axs[0].add_collection(lc_EFPE)
axs[0].add_collection(lc_exp)
axs[0].set_ylim(Delta_l_EFPE.min(), Delta_l_EFPE.max())
axs[0].legend(loc='lower right')
axs[0].set_ylabel(r'$\Delta\lambda$')
axs[1].add_collection(lc_diff)
axs[1].set_ylim(Delta_l_diff.min(), Delta_l_diff.max())
axs[1].set_ylabel(r'$\Delta\lambda - %s$'%(dphase_symbol.strip('$')))
axs[1].set_xlabel(r'$y$')
axs[1].set_xscale('log')
axs[1].xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(minor_log_formatter))
axs[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(minor_log_formatter))
axs[1].set_xlim(ys.min(), ys.max())
fig.colorbar(lc_EFPE, ax=axs, label=r'$e_0^2$')
fig.savefig(plotdir+'/DeltaLambda_EFPE_exp_of_y_'+comparison_name+'.pdf')

#make a figure of dephasing minimized over time and phase
segments_tphimin = [np.column_stack([Mf, Delta_l]) for (Mf, Delta_l) in zip(Mfs, Delta_l_EFPE_tphimin)]
lc_tphimin = mc.LineCollection(segments_tphimin, array=e20s, cmap='viridis', label=r'$\mathtt{pyEFPEHM}$')
fig, ax = plt.subplots(figsize=(10, 8))
ax.add_collection(lc_tphimin)
ax.set_xlim(Mfs.min(), Mfs.max())
ax.set_ylim(Delta_l_EFPE_tphimin.min(), Delta_l_EFPE_tphimin.max())
ax.set_xlabel(r'$M f$')
plt.ylabel(r'$\overline{\Delta\lambda}$')
ax.set_xscale('log')
ax.legend(loc='upper left')
fig.colorbar(lc_tphimin, ax=ax, label=r'$e_0^2$')
fig.tight_layout()
fig.savefig(plotdir+'/eff_DeltaLambda_EFPE_of_Mf_'+comparison_name+'.pdf')

plt.show()



