import numpy as np
import scipy.special
import warnings
from scipy.interpolate import CubicSpline

#function to compute arctan2 with a tolerance, as the atan2tol of LALSimIMRPhenomP.c: when both arguments are below it the angle is degenerate and 0 is returned instead of the roundoff value
def arctan2_tol(y, x, tol=1e-15):
	if (abs(y)<tol) and (abs(x)<tol): return 0.
	else:                             return np.arctan2(y, x)


#function to compute {x^(i+1), i=0,..,nmax-1} efficiently, along a new first axis
def power_range(x, nmax):
	return np.cumprod(np.broadcast_to(x, (nmax,) + np.shape(x)), axis=0)

#function to evaluate the polynomials y + sum_k Q[...,k] x^(k+1) with Horners method
#the rows of Q (and y) to use are selected with the rows kwarg, indexing them at each iteration,
#which is faster than gathering them once when the coefficient table is small enough to stay in cache
def poly_eval_from_Q_y(x, Q, y=None, rows=slice(None)):
	result = x*Q[rows,...,-1]
	for iQ in reversed(range(Q.shape[-1]-1)):
		result = x*(Q[rows,...,iQ] + result)
	if y is not None: result += y[rows]
	return result

#function to construct the cubic spline through the points (t_n, y_n), with t along the first axis of y, as the polynomials y_n + sum_k Q[n,...,k] (t - t_n)^(k+1)
#in each interval [t_n, t_{n+1}], to be evaluated with poly_eval_from_Q_y
def construct_CubicSpline_polynomial(t, y):

	#compute the coefficients of the cubic spline, c[k] multiplying (t - t_n)^(3-k)
	c = CubicSpline(t, y, axis=0).c

	#return the values at the start of each interval and the coefficients of (t - t_n), (t - t_n)^2 and (t - t_n)^3
	return c[3], np.stack([c[2], c[1], c[0]], axis=-1)

#do my custom version of numpy where which is more optimized than numpy where when codition is a boolean
#Where condition is True, yield true_value, otherwise yield false_value
def my_where(condition, true_value, false_value):
	
	#if the condition is a bool, do a python optimized where
	if isinstance(condition, (bool, np.bool_)):
		if condition: return true_value
		else:         return false_value
	
	#otherwise use numpy.where
	else:
		return np.where(condition, true_value, false_value)

#function to perform safe division by scalar type objects
def safe_divide_by_scalar(num, den, min_den=0., out=0.):
	if abs(den) > min_den: return num/den
	else                 : return out

#function to perform safe division by array type objects
def safe_divide_by_array(num, den, min_den=0., out=None, default_dtype=np.float64):
	#if required, make out have the correct shape and value
	if out is None:
		out = np.zeros(np.broadcast(num, den).shape, dtype=default_dtype)
	elif np.isscalar(out):
		out = np.full( np.broadcast(num, den).shape, out, dtype=default_dtype)
	#perform safe division
	return np.divide(num, den, out=out, where=np.abs(den)>min_den)

#function to flip the dense output of a backward (h<0) solve_ivp solution to forward form
#each interpolant is y(x) = y_old + sum_k (h*Q)_k x^k with x=(t - t_old)/h, and time reversal is the substitution
#x = xa*(1 - x') with x' = (t - ta)/(t_old - ta), whose coefficients are c'_j = (-1)^j sum_{k>=j} binom(k,j) xa^k c_k
#xa = 1 for full steps, and the earliest segment is truncated (xa < 1) to start at the first solution time,
#e.g. the time a terminal event was triggered
#returns time-ordered (ts, hs, ys, Qs) arrays of forward interpolants, with shapes (n,), (n,), (n, n_states), (n, n_states, K-1)
def flip_backward_sol(sol):

	#reverse the interpolants into forward time order and stack their polynomial coefficients c_k into an array of shape (n_seg, n_states, K)
	interpolants = sol.interpolants[::-1]
	c = np.stack([np.concatenate([interpolant.y_old[:,None], interpolant.h*interpolant.Q], axis=1) for interpolant in interpolants])
	K = c.shape[2]

	#forward segment breakpoints: consecutive RK steps share their boundary times exactly,
	#and the earliest segment starts at the first solution time
	t_olds = np.array([interpolant.t_old for interpolant in interpolants])
	tas = np.append(sol.ts_sorted[0], t_olds[:-1])
	hs = t_olds - tas

	#truncate the earliest segment by substituting x -> xa*x
	xa = (sol.ts_sorted[0] - t_olds[0])/interpolants[0].h
	c[0] = c[0]*(xa**np.arange(K))

	#apply the binomial flip x -> 1 - x' to all segments at once, i.e. c'_j = (-1)^j sum_{k>=j} binom(k,j) c_k
	kk, jj = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
	c = c @ (((-1.)**jj)*scipy.special.comb(kk, jj))

	#return the flipped segments in the (ts, hs, ys, Qs) form of forward interpolants
	return tas, hs, c[:,:,0], c[:,:,1:]/hs[:,None,None]

#create my own class structure to save the dense result of scipy.integrate.solve_ivp
class ivp_sol_interp:

	#method to initialize class from a scipy.integrate.OdeSolution object, or a time-ordered list of them
	#interpolant times are assumed to be ordered!
	def __init__(self, sol, t_final=None):

		#if a single solution is given, wrap it in a list
		if not isinstance(sol, (list, tuple)): sol = [sol]

		#save all points (including last one), dropping the first point of every solution after the first
		#check that consecutive solutions share the junction point exactly
		for sol_prev, sol_next in zip(sol[:-1], sol[1:]):
			if sol_prev.ts_sorted[-1] != sol_next.ts_sorted[0]:
				raise Exception("Solutions to stitch do not share the junction time (%s != %s)"%(sol_prev.ts_sorted[-1], sol_next.ts_sorted[0]))
		self.all_ts = np.concatenate([sol_i.ts_sorted if i==0 else sol_i.ts_sorted[1:] for i, sol_i in enumerate(sol)])

		#build per-solution arrays of segment times t_n, steps h_n = t_{n+1} - t_n, values at segment start and polynomial coefficients
		#solutions integrated backwards (h<0) are flipped to forward form
		ts, hs, ys, Qs = [], [], [], []
		for sol_i in sol:
			if sol_i.interpolants[0].h < 0:
				ts_i, hs_i, ys_i, Qs_i = flip_backward_sol(sol_i)
			else:
				ts_i = np.array([interpolant.t_old for interpolant in sol_i.interpolants])
				hs_i = np.diff(sol_i.ts_sorted)
				ys_i = np.array([interpolant.y_old for interpolant in sol_i.interpolants])
				Qs_i = np.array([interpolant.Q     for interpolant in sol_i.interpolants])
				#truncate the last segment at the last solution time (e.g. the time a terminal event was triggered) by substituting x -> r*x
				Qs_i[-1] *= (hs_i[-1]/sol_i.interpolants[-1].h)**np.arange(Qs_i.shape[2])
			ts.append(ts_i)
			hs.append(hs_i)
			ys.append(ys_i)
			Qs.append(Qs_i)

		#join the arrays of the different solutions
		self.ts = np.concatenate(ts)
		self.hs = np.concatenate(hs)
		Q = np.concatenate(Qs)

		#store the values at segment start and the polynomial coefficients of the interpolant and its first two derivatives
		self.ys = [np.concatenate(ys), None, None]
		self.Qs = [self.hs[:,None,None]*Q, None, None]
		#compute polynomial coefficients for 1st derivative
		iQ = np.arange(Q.shape[2])
		Q = (1+iQ)*Q
		self.ys[1] = Q[:,:,0]
		self.Qs[1] = Q[:,:,1:]
		#compute polynomial coefficients for 2nd derivative
		iQ = np.arange(Q.shape[2]-1)
		Q = (1+iQ)*Q[:,:,1:]/self.hs[:,None,None]
		self.ys[2] = Q[:,:,0]
		self.Qs[2] = Q[:,:,1:]
		
		#check that times are indeed sorted
		if not np.all(self.ts[:-1]<=self.ts[1:]):
			raise Exception("Interpolants are not sorted in time")

		#check that the segment breakpoints are consistent with the number of interpolants
		assert len(self.all_ts) == len(self.ts) + 1
		
		#if required, shift the time such that the last time corresponds to t_final
		if t_final is not None:
			
			#compute the amount we have to shift the time by
			t_shift = t_final - self.all_ts[-1]

			#update the times
			self.all_ts += t_shift
			self.ts += t_shift
		
	#method to evaluate the interpolant or any derivative of it
	def __call__(self, t, derivative=0, idxs=None):

		#if indexes is None, select all indxs
		if idxs is None: idxs = np.arange(self.Qs[0].shape[1])

		#force t to be a numpy array
		t = np.asarray(t)

		#compute the segments each t is in
		segments = np.searchsorted(self.ts, t, side="right") - 1
		#make sure segments are always greater than 0
		segments = np.maximum(segments, 0)

		#compute the x of the interpolants
		x = (t - self.ts[segments])/self.hs[segments]

		#if there is only one idx, evaluate the polynomial
		if (np.ndim(idxs)==0):
			return poly_eval_from_Q_y(x, self.Qs[derivative][:,idxs], y=self.ys[derivative][:,idxs], rows=segments)
		#otherwise, loop over idxs
		return np.array([poly_eval_from_Q_y(x, self.Qs[derivative][:,i], y=self.ys[derivative][:,i], rows=segments) for i in idxs])

#function to compute all mass parameters from m1, m2
def mass_params_from_m1_m2(m1, m2):

	#check that m1>m2
	if m1<m2: warnings.warn("m1 < m2; expected m1 >= m2.", UserWarning, stacklevel=2)

	#now compute mass related stuff
	M = m1 + m2           #total mass
	mu1, mu2 = m1/M, m2/M #reduced individual masses
	nu = mu1*mu2          #symmetric mass ratio 
	dmu = mu1 - mu2       #dimensionless mass diference

	return M, mu1, mu2, nu, dmu	

#function to concatenate the ranges of indexes i_0[j] <= i < i_f[j], returning these indexes and, for each of them, vals[j] of the range it is in (by default, j)
def concatenated_ranges(i_0, i_f, vals=None):

	#compute how many indexes there are in each range (ranges with i_f[j] <= i_0[j] are empty)
	lens = np.maximum(i_f - i_0, 0)

	#compute the position in the concatenation of the first index of each range
	starts = np.cumsum(lens) - lens

	#concatenate the ranges: np.arange counts all the indexes, and np.repeat shifts those of each range to start at i_0[j]
	idxs = np.arange(np.sum(lens)) + np.repeat(i_0 - starts, lens)

	#find the value vals[j] of the range each index is in, with vals[j] = j by default
	if vals is None: vals = np.arange(len(lens))
	idx_vals = np.repeat(vals, lens)

	return idxs, idx_vals

#function to find the slices i_0 <= i < i_f of consecutive equal values of a non-empty array, returning the pairs (i_0, i_f)
def equal_value_slices(vals):

	#the slices start at the first value and where the value changes
	i_0 = np.concatenate(([0], np.nonzero(vals[1:] != vals[:-1])[0] + 1))

	#each slice ends where the next one starts, and the last one at the end of the array
	i_f = np.append(i_0[1:], len(vals))

	return zip(i_0, i_f)

#function to perform series reversion, i.e. given y = a1*x + a2*x^2 + a3*x^3 ..., obtain x = A_1*y + A_2*y**2 + A_3*y**3
#We assume a to be a numpy array containing coefficients [a1, a2, a3, ...]
#If a has shape (n,m), the coefficients are along the second axis
def series_reversion(a, order=5):
	
	#check if the input order is larger than the maximum order implemented
	max_order=5
	if order>max_order:
		warnings.warn("Input order=%s, but series reversion is implemented only up to order=%s. Reverting to that order."%(order, max_order), UserWarning, stacklevel=2)
		order=max_order
	#consider the case in which order==1 separately, since it is significantly easier
	elif order==1:
		return 1/a[...,[0]]
	elif order<=0:
		raise Exception('order=%s not valid. order has to be an integer >=1.'%(order))

	#consider different possible shapes of a
	if a.ndim==2:
		#if a has two dimensions, transpose it for simplicity
		a = np.transpose(a)
		#initialize array of inverse coefficients A transposed w.r.t what is going to be returned
		A = np.ones((order, a.shape[1]))
		#make a consistent with order
		if   len(a)<order:
			a = np.append(a, np.zeros((order-len(a), a.shape[1])), axis=0)
		elif len(a)>order:
			a = a[:order]
	elif a.ndim==1:
		#initialize array of inverse coefficients A:
		A = np.ones(order)
		#make a consistent with order
		if   len(a)<order:
			a = np.append(a, np.zeros(order-len(a)))
		elif len(a)>order:
			a = a[:order]
	else:
		raise Exception('Shape %s of a is invalid. It has to have 1 or 2 dimensions.'%(a.shape))
	
	#separate a1 from the rest and normalize
	a1 = a[0]
	a = a[1:]/a[0,...]

	#now loop over orders
	for i in range(1,order):
		if   i==1:
			A[1] = -a[0]
		elif i==2:
			a02 = a[0]*a[0]
			A[2] = 2*a02 - a[1]
		elif i==3:
			A[3] = 5*a[0]*a[1] - a[2] - 5*a02*a[0]
		elif i==4:
			A[4] = 6*a[0]*a[2] + 3*a[1]*a[1] + 14*a02*a02 - a[3] - 21*a02*a[1]
	
	#compute a1**-(k+1)
	amk = power_range(1/a1, order)
	
	#now compute A[k] = (a1**-(k+1))*A[k]
	if A.ndim==2:
		return np.transpose(amk*A)
	else:
		return amk*A
