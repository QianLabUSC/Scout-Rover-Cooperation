#!/usr/bin/env python3
import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
import os
import shutil
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
import math

# Set font settings for Times New Roman and Illustrator-editable PDF/PS
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['pdf.fonttype'] = 42  # Ensure PDF embeds fonts as editable Type 42
plt.rcParams['ps.fonttype'] = 42   # Ensure PS embeds fonts as editable Type 42

# Resolve project root (one level up from this file) and ensure a common output dir
_SCRIPT_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..'))
_GENERATE_FIG_DIR = os.path.join(_PROJECT_ROOT, 'generate_figure')
os.makedirs(_GENERATE_FIG_DIR, exist_ok=True)

def rotate_points(x, y, angle_degrees):
	"""Rotate coordinates by angle_degrees counterclockwise about the origin."""
	theta = np.deg2rad(angle_degrees)
	cos_t = np.cos(theta)
	sin_t = np.sin(theta)
	x_rot = cos_t * x - sin_t * y
	y_rot = sin_t * x + cos_t * y
	return x_rot, y_rot

def load_ames_data(csv_file):
    df = pd.read_csv(csv_file)
    x = df['x'].values
    y = df['y'].values
    stiffness = df['value'].values
    return x, y, stiffness

def lowPassFilter(x, y, wc):
	y = y.copy()
	dx = np.diff(x)
	alpha = 1.0 / (1.0 + wc * dx)
	for i in range(1, len(x)):
		a = alpha[i-1]
		y[i] = (1.0 - a) * y[i] + a * y[i-1]
	for i in range(len(x) - 2, -1, -1):
		a = alpha[i]
		y[i] = (1.0 - a) * y[i] + a * y[i+1]
	return y

def data_r2_filter(x, y, stiffness, r2, r2_threshold):
	idx = (r2 > r2_threshold)
	x = x[idx]
	y = y[idx]
	stiffness = stiffness[idx]
	r2_filtered = r2[idx]
	return x, y, stiffness, r2_filtered

def findPenetrationPortion(JointResidualZ):
	# prominence to be tuned
	# this prominence is tuned to find the penetration force peaks
	prominence0 = 50.0
	peaks0, properties0 = find_peaks(JointResidualZ, prominence=prominence0)
	# will only pick penetration force from 30 N to 60 N
	forcePeneLowerThreshold = 30
	forcePeneUpperThreshold = 60
	# find the penetration portion
	peneStartIdx = np.array([], dtype=int)
	peneEndIdx = np.array([], dtype=int)
	for i in range(1, len(peaks0)):
		currPeakIdx = peaks0[i]
		# find the valley between peaks0[i-1] and peaks0[i]
		currValleyIdx = np.argmin(JointResidualZ[peaks0[i - 1] : peaks0[i]])
		currValleyIdx = currValleyIdx + peaks0[i - 1]
		inPenetration = False
		peneStartIdxCurr = currValleyIdx + 1
		peneEndIdxCurr = currPeakIdx
		if JointResidualZ[currValleyIdx + 1] > forcePeneLowerThreshold:
			inPenetration = True
		for j in range(currValleyIdx + 1, currPeakIdx + 1):
			if inPenetration:
				if JointResidualZ[j] > forcePeneUpperThreshold:
					inPenetration = False
					peneEndIdxCurr = j
					break
			else:
				if JointResidualZ[j - 1] < forcePeneLowerThreshold and JointResidualZ[j] > forcePeneLowerThreshold:
					inPenetration = True
					peneStartIdxCurr = j
		peneStartIdx = np.append(peneStartIdx, peneStartIdxCurr)
		peneEndIdx = np.append(peneEndIdx, peneEndIdxCurr)
	return peneStartIdx, peneEndIdx

class WheelRiskModel:
	def __init__(self, risk_metric):
		self.risk_metric = risk_metric
		# Resolve lookup table path relative to this script's directory to be robust to CWD
		script_dir = os.path.dirname(__file__)
		if self.risk_metric == 'slippage':
			self.lookup_table_filepath = os.path.join(script_dir, 'weight_slippage_lookup.csv')
		elif self.risk_metric == 'torque':
			self.lookup_table_filepath = os.path.join(script_dir, 'weight_torque_lookup.csv')
		elif self.risk_metric == 'mu':
			self.lookup_table_filepath = os.path.join(script_dir, 'weight_mu_lookup.csv')
		self.EffectiveWeight, self.Slippage = self.lookup_table_readin(self.lookup_table_filepath)

	def lookup_table_readin(self, file_path):
		# Reads a lookup table from a CSV file and returns it as a DataFrame.
		df = pd.read_csv(file_path)
		# all we need is the step main board time, lat, and lon
		effective_weight = df['effective_weight'].to_numpy(dtype=float)
		if self.risk_metric == 'slippage':
			slippage = df['slippage'].to_numpy(dtype=float)
		elif self.risk_metric == 'torque':
			slippage = df['torque'].to_numpy(dtype=float)
		elif self.risk_metric == 'mu':
			slippage = df['work_per_distance'].to_numpy(dtype=float)
		return effective_weight, slippage

	def calculate_risk(self, effectiveWeight):
		if effectiveWeight < 0.0:
			raise ValueError("Effective weight must be non-negative.")
		elif effectiveWeight < self.EffectiveWeight[0]:
			return 0.0
		elif effectiveWeight > self.EffectiveWeight[-1]:
			print("Effective weight exceeded. Using maximum slippage.")
			return 1.0
		else:
			return np.interp(effectiveWeight, self.EffectiveWeight, self.Slippage)

class GPRInterpolation:
    """Performs GPR interpolation on datasets.

    Attributes
    ----------
    x: np.ndarray
        X position data.
    y: np.ndarray
        Y position data.
    stiff: np.ndarray
        Stiffness data, tied to x-y position.
    gpr: GaussianProcessRegressor
        Fitted Gaussian Process Regressor model.
    """

    def __init__(self, x, y, stiff, noise_level=0.2, length_scale=0.5, sigma_f=5):
        """Initialize the GPRInterpolation class with the given parameters
        
        Parameters
        ----------
        x: np.ndarray
            X position data.
        y: np.ndarray
            Y position data.
        stiff: np.ndarray
            Stiffness data, tied to x-y position.
        noise_level: float
            Initial noise level for WhiteKernel.
        length_scale: float
            Initial length scale for RBF kernel.
        sigma_f: float
            Initial constant value for ConstantKernel.
        """
        self.x = x
        self.y = y
        self.stiff = stiff
        
        # Define kernel
        # Fiddled ESPECIALLY WITH C VALUE
        kernel = C(sigma_f**2, (1e-1, 2)) * RBF(length_scale, (1.5, 3.0)) + WhiteKernel(noise_level, (1e-5, 1))
        # kernel = C(sigma_f**2, (1e-1, 2)) * RBF(length_scale, (6e-1, 1)) + WhiteKernel(noise_level, (1e-5, 1))
        
        # Instantiate and fit the Gaussian Process Regressor
        self.gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=15, random_state=0, normalize_y=True)
        self.X = np.column_stack((self.x, self.y))
        self.gpr.fit(self.X, self.stiff)

    def execute_interpolation(self, x_range, y_range, nx=200, ny=200):
        """Interpolates values over a specified range.
            
        Parameters
        ----------
        x_range: list[float]
            Range of x-values to interpolate over.
        y_range: list[float]
            Range of y-values to interpolate over.
        nx: int
            Number of points in the x-direction.
        ny: int
            Number of points in the y-direction.
        
        Returns
        -------
        z_pred: np.ndarray
            2D array of interpolated stiffness values over the range.
        z_std: np.ndarray
            2D array of standard deviations (uncertainty) over the range.
        """
        
        xx, yy = np.meshgrid(np.linspace(x_range[0], x_range[1], nx),
                             np.linspace(y_range[0], y_range[1], ny))
        Xq = np.column_stack((xx.ravel(), yy.ravel()))
        
        stiffness_pred, stiffness_std = self.gpr.predict(Xq, return_std=True)

        # stiffness_threshold = 5250.0
        # mask = (stiffness_pred.reshape(ny, nx) < stiffness_threshold)
        # xx_danger = xx[mask]
        # yy_danger = yy[mask]

        # data = np.column_stack((xx.ravel(), yy.ravel(), stiffness_pred))
        # df = pd.DataFrame(data, columns=['x', 'y', 'stiffness_pred'])
        # df.to_csv('stiffness_prediction.csv', index=False)
        
        return stiffness_pred.reshape(ny, nx), stiffness_std.reshape(ny, nx)#, xx_danger, yy_danger
    
    def predict_at_point(self, x, y):
        X_star = np.array([[x, y]])
        y_mean, y_cov = self.gpr.predict(X_star, return_cov=True)
        return y_mean[0], np.sqrt(y_cov[0, 0])
    
    def predict_at_points(self, x_array, y_array):
        """Predicts values at multiple specific points.
        
        Parameters
        ----------
        x_array: np.ndarray
            Array of x coordinates.
        y_array: np.ndarray
            Array of y coordinates.
            
        Returns
        -------
        values: np.ndarray
            Predicted stiffness values at the specified points.
        uncertainties: np.ndarray
            Standard deviations (uncertainties) at the specified points.
        """
        # Stack the coordinates into a 2D array of points
        X_pred = np.column_stack((x_array, y_array))
        
        # Use the GPR predict method to get values and uncertainties
        values, uncertainties = self.gpr.predict(X_pred, return_std=True)
        
        return values, uncertainties

    def print_prediction_at_point(self, x, y):
        predicted_stiffness, uncertainty = self.predict_at_point(x, y)
    
        print(f"Prediction at normalized point ({x:.4f}, {y:.4f}):")
        print(f"  Predicted stiffness: {predicted_stiffness:.4f}")
        print(f"  Uncertainty: {uncertainty:.4f}")

class StiffnessMap():
	def __init__(self, folderPath, lowlevelName, highlevelName):
		self.folderPath = folderPath
		self.lowlevelPath = folderPath + lowlevelName
		self.highlevelPath = folderPath + highlevelName
		self.lowlevelReadIn()
		self.highlevelReadIn()
		# self.highlevelGPSCleanUp()
		# make gps into a look up table
		# Create interpolation function
		self.f_lat = interp1d(self.time_highlevel, self.lat	, kind='linear', fill_value="extrapolate")
		self.f_lon = interp1d(self.time_highlevel, self.lon	, kind='linear', fill_value="extrapolate")
		fc = 20
		self.wc = fc * 2.0 * np.pi
		# filter the data
		self.JointResidual0Z_filtered = lowPassFilter(self.time_lowlevel, self.JointResidual0Z, self.wc)
		self.JointResidual2Z_filtered = lowPassFilter(self.time_lowlevel, self.JointResidual2Z, self.wc)
		# initialize empty arrays for step stiffness, step lat, and step lon
		self.step_main_board_time_leg0 = np.array([], dtype=float)
		self.step_stiffness_leg0 = np.array([], dtype=float)
		self.step_lat_leg0 = np.array([], dtype=float)
		self.step_lon_leg0 = np.array([], dtype=float)
		self.step_r2_leg0 = np.array([], dtype=float)
		self.step_crawl_leg0 = np.array([], dtype=int)
		self.step_main_board_time_leg2 = np.array([], dtype=float)
		self.step_stiffness_leg2 = np.array([], dtype=float)
		self.step_lat_leg2 = np.array([], dtype=float)
		self.step_lon_leg2 = np.array([], dtype=float)
		self.step_r2_leg2 = np.array([], dtype=float)
		self.step_crawl_leg2 = np.array([], dtype=int)
		# plot flag, by default true
		self.crawl_plot_flag = True
		self.trot_plot_flag = True

	def lowlevelReadIn(self):
		# Read CSV as Polars DataFrame (all as string for parsing consistency)
		df = pl.read_csv(self.lowlevelPath, schema_overrides={"Time": pl.Utf8,
											"Leg 0 Z": pl.Utf8,
											"Leg 2 Z": pl.Utf8,
											"Joint Residual 0 Z": pl.Utf8,
											"Joint Residual 2 Z": pl.Utf8, 
											"user 1": pl.Utf8,
											"user 2": pl.Utf8,
											"user 5": pl.Utf8,
											"user 8": pl.Utf8,
											"behavior": pl.Utf8},
											infer_schema_length=100000)
		self.time_lowlevel = df['Time'].cast(pl.Float64).to_numpy()
		self.Leg0Z = df['Leg 0 Z'].cast(pl.Float64).to_numpy()
		self.Leg2Z = df['Leg 2 Z'].cast(pl.Float64).to_numpy()
		self.JointResidual0Z = df['Joint Residual 0 Z'].cast(pl.Float64).to_numpy()
		self.JointResidual2Z = df['Joint Residual 2 Z'].cast(pl.Float64).to_numpy()
		self.current_penetrate = df['user 1'].cast(pl.Float64).to_numpy()
		self.science_toe_idx = df['user 2'].cast(pl.Float64).to_numpy()
		self.crawlDepth = - df['user 5'].cast(pl.Float64).to_numpy()
		self.crawlForce = df['user 8'].cast(pl.Float64).to_numpy()
		behavior = [np.fromstring(x.strip("[]"), sep=" ") for x in df["behavior"].to_list()]
		self.custom_mode = np.array([arr[1] for arr in behavior])

	def highlevelReadIn(self):
		df = pl.read_csv(self.highlevelPath)
		# all we need is the step main board time, lat, and lon
		self.time_highlevel = df['main_board_time'].cast(pl.Float64).to_numpy()
		self.lat = df['robot_gps_lat'].cast(pl.Float64).to_numpy() * 1.0e7
		self.lon = df['robot_gps_lon'].cast(pl.Float64).to_numpy() * 1.0e7

	def highlevelGPSCleanUp(self):
		idx = (self.lat != 0) & (self.lon != 0)
		self.time_highlevel = self.time_highlevel[idx]
		self.lat = self.lat[idx]
		self.lon = self.lon[idx]
		time_last_sample = self.time_highlevel[0]
		time_high_value = np.array([self.time_highlevel[0]], dtype=float)
		lat = np.array([self.lat[0]], dtype=float)
		lon = np.array([self.lon[0]], dtype=float)
		for i in range(1, len(self.time_highlevel)):
			if self.lat[i] != self.lat[i - 1] or self.lon[i] != self.lon[i - 1] or self.time_highlevel[i] > time_last_sample + 1.0:
				time_last_sample = self.time_highlevel[i]
				time_high_value = np.append(time_high_value, time_last_sample)
				lat = np.append(lat, self.lat[i])
				lon = np.append(lon, self.lon[i])
		self.time_highlevel = time_high_value
		self.lat = lat
		self.lon = lon

	def gps2local(self):
		# convert GPS to local coordinates
		# using the reference point as the origin
		self.lon_ref = self.step_lon_leg0[0]
		self.lat_ref = self.step_lat_leg0[0]
		x0 = (self.step_lon_leg0 - self.lon_ref) * 111320 * np.cos(np.radians(self.lat_ref))
		y0 = (self.step_lat_leg0 - self.lat_ref) * 110574
		x2 = (self.step_lon_leg2 - self.lon_ref) * 111320 * np.cos(np.radians(self.lat_ref))
		y2 = (self.step_lat_leg2 - self.lat_ref) * 110574
		# Rotate 135 degrees CCW
		self.x_local_leg0, self.y_local_leg0 = rotate_points(x0, y0, 135.0)
		self.x_local_leg2, self.y_local_leg2 = rotate_points(x2, y2, 135.0)
	
	def exportStiffnessMap(self):
		# Create a Polars DataFrame from your arrays
		df_leg0 = pl.DataFrame({
			"step_main_board_time": self.step_main_board_time_leg0,
			"step_stiffness": self.step_stiffness_leg0,
			"step_lat": self.step_lat_leg0,
			"step_lon": self.step_lon_leg0,
			"step_r2": self.step_r2_leg0,
			"step_crawl": self.step_crawl_leg0
		})
		# Write the DataFrame to a CSV file
		df_leg0.write_csv(self.folderPath + "StiffnessMapLeg0.csv")
		# Create a Polars DataFrame from your arrays
		df_leg2 = pl.DataFrame({
			"step_main_board_time": self.step_main_board_time_leg2,
			"step_stiffness": self.step_stiffness_leg2,
			"step_lat": self.step_lat_leg2,
			"step_lon": self.step_lon_leg2,
			"step_r2": self.step_r2_leg2,
			"step_crawl": self.step_crawl_leg2
		})
		# Write the DataFrame to a CSV file
		df_leg2.write_csv(self.folderPath + "StiffnessMapLeg2.csv")

	def forceDepthPlot(self, depth, force, slope, intercept, plot_filename, curr_pene_time):
		fig, ax = plt.subplots()
		ax.plot(depth, force, label='Raw Data')
		depth_fit = np.array([np.min(depth), np.max(depth)])
		force_fit = slope * depth_fit + intercept
		ax.plot(depth_fit, force_fit, label='Linear Fit')
		ax.set_xlim([min(depth), max(depth)])
		ax.set_ylim([min(force), max(force)])
		ax.set_xlabel("Depth (m)")
		ax.set_ylabel("Force (N)")
		ax.set_title(f"Force vs Depth\nTime: {curr_pene_time:.2f}, Slope: {slope:.2f}")
		ax.legend()
		fig.tight_layout()
		# Save the figure
		fig.savefig(self.folderPath + plot_filename)
		plt.close(fig)

	def stiffness_calculation(self, depth, force):
		maxforce = np.max(force)
		# force that we recognize as start penetration
		# if the maxforce is small, we select the force threshold as 0.90*maxforce, this ensures we get data even if max penetration force is below 10
		min_force_threshold = min(12.0, 0.50*maxforce)
		# we start searching from the zero height
		# sometimes the depth always greater than 0.0, so we select -0.02
		# the function argmax will give index 0 if cannot find even one satisfying the condition
		depth_zero_idx = 0 #np.argmax(depth > -0.02)
		start_pene_idx = depth_zero_idx
		for i in range(depth_zero_idx, len(depth)):
			if force[i] > min_force_threshold:
				start_pene_idx = i
				break
		# Perform linear fit
		# find penetration end idx
		max_force_threshold = 0.9 * maxforce
		for i in range(depth_zero_idx, len(depth)):
			if force[i] < max_force_threshold:
				end_pene_idx = i
		# Fit model
		model = LinearRegression()
		depth = depth[start_pene_idx:end_pene_idx]
		force = force[start_pene_idx:end_pene_idx]
		model.fit(depth.reshape(-1, 1), force)
		# Get parameters
		slope = model.coef_[0]
		intercept = model.intercept_
		# Calculate R2
		r2 = model.score(depth.reshape(-1, 1), force)
		return slope, r2, intercept

	def save_crawl_stiffness_leg0(self, curr_pene_time, depth, force, stiffness, r2, intercept):
		# find the corresponding lat and lon
		self.step_main_board_time_leg0 = np.append(self.step_main_board_time_leg0, curr_pene_time)
		self.step_stiffness_leg0 = np.append(self.step_stiffness_leg0, stiffness)
		self.step_lat_leg0 = np.append(self.step_lat_leg0, self.f_lat(curr_pene_time))
		self.step_lon_leg0 = np.append(self.step_lon_leg0, self.f_lon(curr_pene_time))
		self.step_r2_leg0 = np.append(self.step_r2_leg0, r2)
		self.step_crawl_leg0 = np.append(self.step_crawl_leg0, 1)
		if self.crawl_plot_flag:
			plot_filename = f"crawl_plot/leg0/crawl_leg0_step_{self.crawl_num0:d}.png"
			self.forceDepthPlot(depth, force, stiffness, intercept, plot_filename, curr_pene_time)

	def save_crawl_stiffness_leg2(self, curr_pene_time, depth, force, stiffness, r2, intercept):
		# find the corresponding lat and lon
		idx = np.searchsorted(self.time_highlevel, curr_pene_time)
		self.step_main_board_time_leg2 = np.append(self.step_main_board_time_leg2, curr_pene_time)
		self.step_stiffness_leg2 = np.append(self.step_stiffness_leg2, stiffness)
		self.step_lat_leg2 = np.append(self.step_lat_leg2, self.f_lat(curr_pene_time))
		self.step_lon_leg2 = np.append(self.step_lon_leg2, self.f_lon(curr_pene_time))
		self.step_r2_leg2 = np.append(self.step_r2_leg2, r2)
		self.step_crawl_leg2 = np.append(self.step_crawl_leg2, 1)
		if self.crawl_plot_flag:
			plot_filename = f"crawl_plot/leg2/crawl_leg2_step_{self.crawl_num2:d}.png"
			self.forceDepthPlot(depth, force, stiffness, intercept, plot_filename, curr_pene_time)

	def crawlStiffnessGen(self):
		curr_pene = False
		pene_leg_idx = -1
		# if we want to plot, delete the previous crawl plot folder
		if self.crawl_plot_flag and os.path.exists(self.folderPath + "crawl_plot"):
			shutil.rmtree(self.folderPath + "crawl_plot")
			# Create the directory
			os.makedirs(self.folderPath + "crawl_plot/leg0")
			os.makedirs(self.folderPath + "crawl_plot/leg2")
		# check if in crawl mode
		self.crawl_num0 = 0
		self.crawl_num2 = 0
		for i in range(len(self.time_lowlevel)):
			if abs(self.custom_mode[i] - 117440512) < 1e4 and abs(self.current_penetrate[i] - 1.0) < 1e-4:
				if not curr_pene:
					# reset the start penetration index
					curr_pene_time = self.time_lowlevel[i]
					pene_start_idx = i
				# we are in crawl mode
				# if change of penetration leg is triggered
				if abs(self.science_toe_idx[i] - pene_leg_idx) > 1e-4:
					# if already in penetration, calculate the stiffness
					if curr_pene:
						# calculate stiffness
						depth = self.crawlDepth[pene_start_idx : i + 1]
						force = self.crawlForce[pene_start_idx : i + 1]
						stiffness, r2, intercept = self.stiffness_calculation(depth, force)
						if pene_leg_idx == 0:
							self.crawl_num0 += 1
							self.save_crawl_stiffness_leg0(curr_pene_time, depth, force, stiffness, r2, intercept)
						elif pene_leg_idx == 2:
							self.crawl_num2 += 1
							self.save_crawl_stiffness_leg2(curr_pene_time, depth, force, stiffness, r2, intercept)
						# reset the start penetration index
						curr_pene_time = self.time_lowlevel[i]
						pene_start_idx = i
					# update the current penetration leg index
					pene_leg_idx = self.science_toe_idx[i]
				curr_pene = True
			else:
				if curr_pene:
					# calculate stiffness
					depth = self.crawlDepth[pene_start_idx : i + 1]
					force = self.crawlForce[pene_start_idx : i + 1]
					stiffness, r2, intercept = self.stiffness_calculation(depth, force)
					if pene_leg_idx == 0:
						self.crawl_num0 += 1
						self.save_crawl_stiffness_leg0(curr_pene_time, depth, force, stiffness, r2, intercept)
					elif pene_leg_idx == 2:
						self.crawl_num2 += 1
						self.save_crawl_stiffness_leg2(curr_pene_time, depth, force, stiffness, r2, intercept)
					curr_pene = False

	def trotStiffnessGen(self):
		# if we want to plot, delete the previous trot plot folder
		if self.trot_plot_flag and os.path.exists(self.folderPath + "trot_plot"):
			shutil.rmtree(self.folderPath + "trot_plot")
			# Create the directory
			os.makedirs(self.folderPath + "trot_plot/leg0")
			os.makedirs(self.folderPath + "trot_plot/leg2")
		# leg 0
		peneStartIdx_leg0, peneEndIdx_leg0 = findPenetrationPortion(self.JointResidual0Z_filtered)
		self.trot_num0 = 0
		for j in range(len(peneStartIdx_leg0)):
			startIdxAuto_j = peneStartIdx_leg0[j]
			endIdxAuto_j = peneEndIdx_leg0[j]
			depth = - self.Leg0Z[startIdxAuto_j : endIdxAuto_j + 1]
			force = self.JointResidual0Z[startIdxAuto_j : endIdxAuto_j + 1]
			# Fit model
			model = LinearRegression()
			model.fit(depth.reshape(-1, 1), force)
			# Get parameters
			slope = model.coef_[0]
			intercept = model.intercept_
			# Calculate R2
			r2 = model.score(depth.reshape(-1, 1), force)
			if slope > 0.0:
				self.trot_num0 += 1
				# append the slope, intercept, and r2 to the step stiffness, step lat, and step lon
				self.step_stiffness_leg0 = np.append(self.step_stiffness_leg0, slope)
				# find the corresponding lat and lon
				step_time = 0.5 * (self.time_lowlevel[startIdxAuto_j] + self.time_lowlevel[endIdxAuto_j])
				self.step_main_board_time_leg0 = np.append(self.step_main_board_time_leg0, step_time)
				idx = np.searchsorted(self.time_highlevel, step_time)
				self.step_lat_leg0 = np.append(self.step_lat_leg0, self.f_lat(step_time))
				self.step_lon_leg0 = np.append(self.step_lon_leg0, self.f_lon(step_time))
				self.step_r2_leg0 = np.append(self.step_r2_leg0, r2)
				self.step_crawl_leg0 = np.append(self.step_crawl_leg0, 0)
				if self.trot_plot_flag:
					plot_filename = f"trot_plot/leg0/trot_leg0_step_{self.trot_num0:d}.png"
					self.forceDepthPlot(depth, force, slope, intercept, plot_filename, step_time)
		# leg 2
		peneStartIdx_leg2, peneEndIdx_leg2 = findPenetrationPortion(self.JointResidual2Z_filtered)
		self.trot_num2 = 0
		for j in range(len(peneStartIdx_leg2)):
			startIdxAuto_j = peneStartIdx_leg2[j]
			endIdxAuto_j = peneEndIdx_leg2[j]
			depth = - self.Leg0Z[startIdxAuto_j : endIdxAuto_j + 1]
			force = self.JointResidual0Z[startIdxAuto_j : endIdxAuto_j + 1]
			# Fit model
			model = LinearRegression()
			model.fit(depth.reshape(-1, 1), force)
			# Get parameters
			slope = model.coef_[0]
			intercept = model.intercept_
			# Calculate R2
			r2 = model.score(depth.reshape(-1, 1), force)
			if slope > 0.0:
				self.trot_num2 += 1
				# append the slope, intercept, and r2 to the step stiffness, step lat, and step lon
				self.step_stiffness_leg2 = np.append(self.step_stiffness_leg2, slope)
				# find the corresponding lat and lon
				step_time = 0.5 * (self.time_lowlevel[startIdxAuto_j] + self.time_lowlevel[endIdxAuto_j])
				self.step_main_board_time_leg2 = np.append(self.step_main_board_time_leg2, step_time)
				idx = np.searchsorted(self.time_highlevel, step_time)
				self.step_lat_leg2 = np.append(self.step_lat_leg2, self.f_lat(step_time))
				self.step_lon_leg2 = np.append(self.step_lon_leg2, self.f_lon(step_time))
				self.step_r2_leg2 = np.append(self.step_r2_leg2, r2)
				self.step_crawl_leg2 = np.append(self.step_crawl_leg2, 0)
				if self.trot_plot_flag:
					plot_filename = f"trot_plot/leg2/trot_leg2_step_{self.trot_num2:d}.png"
					self.forceDepthPlot(depth, force, slope, intercept, plot_filename, step_time)

def stacked_risk_map(risk_metric):
	csv_file = '../data/Ames/mapdata/overall.9a'
	x, y, stiffness = load_ames_data(csv_file)
	stiffness = stiffness / 100.0 / 4.0
	gpr_model = GPRInterpolation(x, y, stiffness)
	x_range = [0, 4]
	y_range = [0, 6]
	# Execute interpolation
	z_pred, z_std = gpr_model.execute_interpolation(x_range, y_range)
	num_slices = 4  # Number of stacked slices
	# colors = [(94/255, 0/255, 68/255),  # Red
	# 			(94/255, 127/255, 68/255),  # Purple (middle)
	# 			(94/255, 255/255, 94/255)]  # Blue
	# cmap = LinearSegmentedColormap.from_list("RedPurpleBlue", colors, N=256)

	# Define X, Y coordinates based on z_pred size
	x_values = np.linspace(0, 4, z_pred.shape[1])  # 10 points from 0 to 4
	y_values = np.linspace(0, 6, z_pred.shape[0])  # 15 points from 0 to 6

	payload_values = np.linspace(0.0, 60, num_slices)  # 10 frequency levels

	# rover params
	roverweight = 18.55
	# R and ell in cm
	R = 13.97
	# ell = 8.0772
	ell = 1.0
	wheel_risk_model = WheelRiskModel(risk_metric)

	# Initialize 3D array for payload
	payload_map = np.zeros((len(y_values), len(x_values), len(payload_values)))

	# Compute penetration depth (d), step size (s), and velocity (v_x) for each (x, y, f)
	for i, y in enumerate(y_values):
		for j, x in enumerate(x_values):
			k_phi = z_pred[i, j]  # Terrain stiffness
			if k_phi == 0:
				continue  # Avoid division by zeroW
			# Compute velocity for different frequencies
			for k, payload in enumerate(payload_values):
				# Compute effective weight
				zeta = k_phi * 0.8
				effective_weight = 0.25 * (roverweight + payload) * 9.81 / R / R / ell / zeta
				payload_map[i, j, k] = wheel_risk_model.calculate_risk(effective_weight)
	if risk_metric == 'torque':
		payload_map = payload_map * 0.25 * (roverweight + payload) * 9.81 * R / 100.0

	# Calculate immobilization area (slip ratio > 90%)
	if risk_metric == 'slippage':
		# Calculate cell area
		dx = (x_range[1] - x_range[0]) / len(x_values)
		dy = (y_range[1] - y_range[0]) / len(y_values)
		cell_area = dx * dy
		
		print("\n" + "="*60)
		print("IMMOBILIZATION AREA ANALYSIS (Slip Ratio > 90%)")
		print("="*60)
		
		immobilization_threshold = 0.9  # 90% slip ratio
		total_area = (x_range[1] - x_range[0]) * (y_range[1] - y_range[0])
		
		for k, payload in enumerate(payload_values):
			slip_ratio_slice = payload_map[:, :, k]
			immobilized_mask = slip_ratio_slice > immobilization_threshold
			immobilized_cells = np.sum(immobilized_mask)
			immobilized_area = immobilized_cells * cell_area
			immobilized_percentage = (immobilized_area / total_area) * 100.0
			
			print(f"\nPayload: {payload:.1f} kg")
			print(f"  Immobilization area: {immobilized_area:.4f} m²")
			print(f"  Percentage of total area: {immobilized_percentage:.2f}%")
			print(f"  Number of immobilized cells: {immobilized_cells} / {slip_ratio_slice.size}")
		
		# Calculate overall immobilization (any payload)
		# Find maximum slip ratio across all payloads for each cell
		max_slip_ratio = np.max(payload_map, axis=2)
		overall_immobilized_mask = max_slip_ratio > immobilization_threshold
		overall_immobilized_cells = np.sum(overall_immobilized_mask)
		overall_immobilized_area = overall_immobilized_cells * cell_area
		overall_immobilized_percentage = (overall_immobilized_area / total_area) * 100.0
		
		print(f"\n{'='*60}")
		print(f"OVERALL (Maximum across all payloads):")
		print(f"  Immobilization area: {overall_immobilized_area:.4f} m²")
		print(f"  Percentage of total area: {overall_immobilized_percentage:.2f}%")
		print(f"  Number of immobilized cells: {overall_immobilized_cells} / {max_slip_ratio.size}")
		print("="*60 + "\n")

	# --- 3D Stacked Plot (Matplotlib) ---
	fig = plt.figure(figsize=(8, 12))
	ax = fig.add_subplot(111, projection='3d')
	norm = plt.Normalize(vmin=0.0, vmax=payload_map.max())
	
	cmap = plt.get_cmap('jet')
	# Sample middle part (e.g., 0.4 to 0.6)
	start, end = 0.05, 0.95
	N = 256
	colors = cmap(np.linspace(start, end, N))
	# Create a new colormap from the subset
	middle_cmap = LinearSegmentedColormap.from_list('jet_middle', colors)
	
	# cmap = plt.cm.rainbow

	# Create a meshgrid for X and Y
	X, Y = np.meshgrid(x_values, y_values)

	# Loop over 10 payload slices and stack them in 3D
	for k, f_idx in enumerate(range(len(payload_values))):
		Z = np.full_like(X, payload_values[f_idx])  # Set Z-axis as payload
		# ax.plot_surface(X, Y, Z, facecolors=cmap(payload_map[:, :, f_idx] / payload_map.max()), shade=False, alpha=0.9)
		ax.plot_surface(X, Y, Z, facecolors=middle_cmap(norm(payload_map[:, :, f_idx])), shade=False, alpha=0.9)

	# adjust the x axis
	ax.set_xlim(x_range)
	ax.set_xticks(np.arange(x_range[0], x_range[1] + 1, 1))
	# adjust the y axis
	ax.set_ylim(y_range)
	ax.set_yticks(np.arange(y_range[0], y_range[1] + 1, 1))
	# Labels and styling
	ax.set_xlabel("x (m)", fontname="Times New Roman")
	ax.set_ylabel("y (m)", fontname="Times New Roman")
	ax.set_zlabel("Sensor payload (kg)", fontname="Times New Roman")
	# Colorbar
	# ax.set_title("3D Stacked Slippage Maps Across Payloads", fontname="Times New Roman")
	ax.view_init(elev=15, azim=-155)  # Adjust viewing angle
	ax.set_proj_type('ortho')   # parallel projection (good for technical figs)
	# Make Z look stretched relative to X and Y
	ax.set_box_aspect([1, 1, 1.05])   # [X, Y, Z] ratios
	ax.grid(False)

	z_range = [-1, payload_values[-1] + 5.0]
	ax.set_zlim(z_range)
	ax.set_zticks(payload_values)

	from mpl_toolkits.mplot3d import proj3d
	from matplotlib.patches import FancyArrowPatch

	# --- Helper for 3D arrows ---
	class Arrow3D(FancyArrowPatch):
		def __init__(self, xs, ys, zs, *args, **kwargs):
			super().__init__((0,0), (0,0), *args, **kwargs)
			self._verts3d = xs, ys, zs

		def draw(self, renderer):
			xs3d, ys3d, zs3d = self._verts3d
			proj = renderer.M if hasattr(renderer, "M") else self.axes.get_proj()
			xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, proj)
			self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
			super().draw(renderer)

		def do_3d_projection(self, renderer=None):
			xs3d, ys3d, zs3d = self._verts3d
			proj = renderer.M if (renderer and hasattr(renderer, "M")) else self.axes.get_proj()
			xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, proj)
			self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
			return np.min(zs)   # depth sorting

	# --- Add custom arrow axes ---
	arrow_prop = dict(mutation_scale=10, lw=1, arrowstyle="-|>", color="k")
	ax.add_artist(Arrow3D([-0.1, 4.5], [0, 0], [-1, -1], **arrow_prop))  # X
	ax.add_artist(Arrow3D([0, 0], [-0.1, 6.5], [-1, -1], **arrow_prop))  # Y
	ax.add_artist(Arrow3D([0, 0], [6, 6], [-1, payload_values[-1] + 10], **arrow_prop))    # Z

	for spine in ax.spines.values():
		spine.set_visible(False)

	# Create ScalarMappable for colorbar
	# norm = colors.Normalize(0.0, vmax=payload_map.max())
	mappable = cm.ScalarMappable(norm=norm, cmap=middle_cmap)
	mappable.set_array([])  # Needed for colorbar
	ax.xaxis.pane.set_visible(False)
	ax.yaxis.pane.set_visible(False)
	ax.zaxis.pane.set_visible(False)
	# Show plot
	if risk_metric == 'slippage':
		fig.colorbar(mappable, ax=ax, label="Slip ratio", shrink=0.6)
	elif risk_metric == 'torque':
		fig.colorbar(mappable, ax=ax, label="Drive torque (N/m)", shrink=0.4)
	plt.tight_layout()
	# plt.show()
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_stack.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_stack.eps"), format="eps", dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_stack.pdf"), format="pdf", dpi=300, bbox_inches='tight')

	# --- 2D Subplots (one slice per payload) ---
	# Arrange subplots in a roughly square grid
	ncols = int(math.ceil(math.sqrt(num_slices)))
	nrows = int(math.ceil(num_slices / ncols))
	fig2, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5 * nrows), constrained_layout=True)
	axes = np.atleast_1d(axes).ravel()

	for k in range(num_slices):
		ax_k = axes[k]
		im = ax_k.imshow(
			payload_map[:, :, k],
			origin='lower',
			extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
			cmap=middle_cmap,
			norm=norm,
		)
		ax_k.set_title(f"Payload: {payload_values[k]:.0f} kg")
		ax_k.set_xlabel("x (m)")
		ax_k.set_ylabel("y (m)")
		ax_k.set_aspect('equal')

	# Hide any unused axes
	for k in range(num_slices, len(axes)):
		axes[k].set_visible(False)

	# Shared colorbar
	if risk_metric == 'slippage':
		cbar_label = "Slip ratio"
	elif risk_metric == 'torque':
		cbar_label = "Drive torque (N/m)"
	else:
		cbar_label = "Risk"
	fig2.colorbar(im, ax=axes.tolist(), shrink=0.9, label=cbar_label)

	# Save the 2D subplots figure
	fig2.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_slices_grid.png"), dpi=300, bbox_inches='tight')
	fig2.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_slices_grid.eps"), format="eps", dpi=300, bbox_inches='tight')
	fig2.savefig(os.path.join(_GENERATE_FIG_DIR, "risk_slices_grid.pdf"), format="pdf", dpi=300, bbox_inches='tight')

def ames_risk_map():
	csv_file = '../data/Ames/mapdata/overall.9a'
	x, y, stiffness = load_ames_data(csv_file)
	stiffness = stiffness / 100.0 / 4.0
	# Define range for interpolation
	x_range = [x.min(), x.max()]
	y_range = [y.min(), y.max()]

	'''
	# Initialize GPRInterpolation
	gpr_model = GPRInterpolation(x, y, stiffness/100.0/12.0)

	# Execute interpolation
	# z_pred, z_std, xx_danger, yy_danger = gpr_model.execute_interpolation(x_range, y_range)
	z_pred, z_std = gpr_model.execute_interpolation(x_range, y_range)
	print("Interpolated values:\n", z_pred)
	print("\nUncertainty (standard deviation):\n", z_std)

	# z_pred_under_threshold = z_pred < stiffness_threshold

	# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
	fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))

	im1 = ax1.imshow(z_pred, cmap='viridis', extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
	ax1.set_xlim(x_range)
	ax1.set_ylim(y_range)
	ax1.set_title('Predicted Stiffness')
	fig.colorbar(im1, ax=ax1, label='Stiffness (N/cm³)')
	# ax1.scatter(xx_danger, yy_danger)
	# ax1.scatter(x, y, c='red', s=1, label='Data Points')
	# ax1.plot(stiffness_map.x_local_leg0, stiffness_map.y_local_leg0)
	'''
	
	# rover traversal risk
	# scaling factor
	
	zeta = stiffness * 0.8
	# rover params
	roverweight = 18.55
	# R and ell in cm
	R = 13.97
	# ell = 8.0772
	ell = 1.0
	payload = 0.0
	effective_weight = 0.25 * (roverweight + payload) * 9.81 / R / R / ell / zeta
	risk_metric = 'slippage'
	wheel_risk_model = WheelRiskModel(risk_metric)
	slippage = np.zeros(len(zeta), dtype=float)
	for i in range(len(stiffness)):
		slippage[i] = wheel_risk_model.calculate_risk(effective_weight[i])
	if risk_metric == 'torque':
		slippage = slippage * 0.25 * (roverweight + payload) * 9.81 * R / 100.0
	# Initialize GPRInterpolation
	gpr_model = GPRInterpolation(x, y, slippage)

	# Execute interpolation
	z_pred, z_std = gpr_model.execute_interpolation(x_range, y_range)
	print("Interpolated values:\n", z_pred)
	print("\nUncertainty (standard deviation):\n", z_std)

	# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
	fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))

	im1 = ax1.imshow(z_pred, cmap='viridis', extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
	ax1.set_xlim(x_range)
	ax1.set_ylim(y_range)
	if risk_metric == 'slippage':
		ax1.set_title('Predicted Slippage')
		fig.colorbar(im1, ax=ax1, label='Slippage')
	elif risk_metric == 'torque':
		ax1.set_title('Axle torque')
		fig.colorbar(im1, ax=ax1, label='Torque (Nm)')
	elif risk_metric == 'mu':
		ax1.set_title('Work per Distance')
		fig.colorbar(im1, ax=ax1, label='Work')
	
	ax1.set_xlabel('X (m)')
	ax1.set_ylabel('Y (m)')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.eps"), format='eps', dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.svg"), format='svg', dpi=300, bbox_inches='tight')

	plt.tight_layout()
	# plt.show()

def ws25_uncertainty_map():
	"""Generate uncertainty map for WS25 stiffness predictions"""
	try:
		# Load data
		folderpath = os.path.join(_PROJECT_ROOT, 'data', 'WS25', '2025-08-05_061231_Ws25_aug_5_loc_1d-1_t1')
		lookup_table_file = os.path.join(folderpath, 'StiffnessMapLeg0.csv')
		
		if not os.path.exists(lookup_table_file):
			print(f"File not found: {lookup_table_file}")
			return
		
		# Load data
		df = pd.read_csv(lookup_table_file)
		
		# Convert GPS to local coordinates using first point as reference, then rotate 135 deg CCW
		lon_ref = df['step_lon'].iloc[0]
		lat_ref = df['step_lat'].iloc[0]
		x_raw = (df['step_lon'] - lon_ref) * 111320 * np.cos(np.radians(lat_ref))
		y_raw = (df['step_lat'] - lat_ref) * 110574
		x, y = rotate_points(x_raw, y_raw, 135.0)
		
		# Get stiffness and R² data
		stiffness = df['step_stiffness'].values
		r2 = df['step_r2'].values
		
		# Filter data based on R² threshold
		x_filtered, y_filtered, stiffness_filtered, r2_filtered = data_r2_filter(x, y, stiffness, r2, 0.6)
		
		# Create figure
		fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
		fig.suptitle('WS25 Stiffness Uncertainty Analysis', fontsize=16, fontweight='bold')
		
		# Create grid for interpolation
		xi = np.linspace(x.min(), x.max(), 100)
		yi = np.linspace(y.min(), y.max(), 100)
		XI, YI = np.meshgrid(xi, yi)
		
		# Fit GPR to stiffness data and get prediction uncertainty
		gpr_stiffness = GaussianProcessRegressor(kernel=1.0 * RBF(length_scale=1.0), alpha=0.1)
		gpr_stiffness.fit(np.column_stack([x_filtered, y_filtered]), stiffness_filtered)
		
		# Get both mean prediction and standard deviation
		stiffness_mean, stiffness_std = gpr_stiffness.predict(np.column_stack([XI.ravel(), YI.ravel()]), return_std=True)
		stiffness_mean = stiffness_mean.reshape(XI.shape)
		stiffness_std = stiffness_std.reshape(XI.shape)
		
		# Plot stiffness prediction uncertainty (standard deviation)
		im1 = ax1.contourf(XI, YI, stiffness_std, levels=20, cmap='Reds', alpha=0.8)
		ax1.scatter(x_filtered, y_filtered, c=stiffness_filtered, cmap='viridis', s=20, alpha=0.8, edgecolors='black', linewidth=0.5)
		ax1.set_title('Stiffness Prediction Uncertainty (Std Dev)')
		ax1.set_xlabel('X (m)')
		ax1.set_ylabel('Y (m)')
		ax1.set_aspect('equal')
		cbar1 = fig.colorbar(im1, ax=ax1, label='Stiffness Std Dev')
		
		# Plot stiffness mean prediction for comparison
		im2 = ax2.contourf(XI, YI, stiffness_mean, levels=20, cmap='viridis', alpha=0.8)
		ax2.scatter(x_filtered, y_filtered, c=stiffness_filtered, cmap='viridis', s=20, alpha=0.8, edgecolors='black', linewidth=0.5)
		ax2.set_title('Stiffness Mean Prediction')
		ax2.set_xlabel('X (m)')
		ax2.set_ylabel('Y (m)')
		ax2.set_aspect('equal')
		cbar2 = fig.colorbar(im2, ax=ax2, label='Stiffness (N/m)')
		
		# Add statistics
		ax1.text(0.02, 0.98, f'Mean Std Dev: {stiffness_std.mean():.1f}\nMax Std Dev: {stiffness_std.max():.1f}', 
		         transform=ax1.transAxes, verticalalignment='top', 
		         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
		
		plt.tight_layout()
		plt.savefig(os.path.join(_GENERATE_FIG_DIR, 'stiffness_uncertainty_map.pdf'), dpi=300, bbox_inches='tight')
		plt.savefig(os.path.join(_GENERATE_FIG_DIR, 'stiffness_uncertainty_map.png'), dpi=300, bbox_inches='tight')
		# plt.show()
		
		# Print uncertainty statistics
		print(f"Stiffness Prediction Uncertainty Statistics:")
		print(f"  Mean Std Dev: {stiffness_std.mean():.2f} N/m")
		print(f"  Std of Std Dev: {stiffness_std.std():.2f} N/m")
		print(f"  Min Std Dev: {stiffness_std.min():.2f} N/m")
		print(f"  Max Std Dev: {stiffness_std.max():.2f} N/m")
		print(f"  Median Std Dev: {np.median(stiffness_std):.2f} N/m")
		
	except Exception as e:
		print(f"Error in stiffness uncertainty analysis: {e}")

def ws25_speed_analysis():
	"""Generate speed analysis plots comparing commanded vs actual velocities"""
	try:
		# Load commanded velocity data
		naive_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path_cmd_vel.csv')
		safe_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path_cmd_vel.csv')
		
		# Load actual rover path data
		rover_naive_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path.csv')
		rover_safe_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path.csv')
		
		fig, axes = plt.subplots(2, 2, figsize=(30, 10))
		fig.suptitle('Rover Speed Analysis: Commanded vs Actual', fontsize=16, fontweight='bold')
		
		# Create twin axes for each subplot (only linear velocity plots)
		ax1_left = axes[0, 0]
		ax1_right = ax1_left.twinx()
		ax2_left = axes[1, 0]
		ax2_right = ax2_left.twinx()
		
		# Hide the angular velocity subplots
		axes[0, 1].set_visible(False)
		axes[1, 1].set_visible(False)
		
		# Process naive path
		if os.path.exists(naive_cmd_file) and os.path.exists(rover_naive_path_file):
			naive_cmd_df = pd.read_csv(naive_cmd_file)
			rover_naive_df = pd.read_csv(rover_naive_path_file)
			
			# Convert GPS to local coordinates for actual path
			rover_naive_lon_ref = rover_naive_df['longitude'].iloc[0]
			rover_naive_lat_ref = rover_naive_df['latitude'].iloc[0]
			xn = (rover_naive_df['longitude'] - rover_naive_lon_ref) * 111320 * np.cos(np.radians(rover_naive_lat_ref))
			yn = (rover_naive_df['latitude'] - rover_naive_lat_ref) * 110574
			rover_naive_x_local, rover_naive_y_local = rotate_points(xn, yn, 135.0)
			
			# Calculate actual speed with moving average
			rover_naive_time = rover_naive_df['sec'] + rover_naive_df['nanosec'] * 1e-9
			rover_naive_distances = np.sqrt(np.diff(rover_naive_x_local)**2 + np.diff(rover_naive_y_local)**2)
			rover_naive_time_diffs = np.diff(rover_naive_time)
			rover_naive_speeds_raw = rover_naive_distances / rover_naive_time_diffs
			window_size = 5
			rover_naive_speeds = np.convolve(rover_naive_speeds_raw, np.ones(window_size)/window_size, mode='same')
			rover_naive_speeds = np.append(rover_naive_speeds, rover_naive_speeds[-1])
			
			# Set specific time range for naive path: 150s to 217s (relative to path start)
			naive_path_start_time = naive_cmd_df['sys_time_sec'].iloc[0]
			naive_start_offset = 150.0
			naive_end_offset = 217.0
			naive_start_time = naive_path_start_time + naive_start_offset
			naive_end_time = naive_path_start_time + naive_end_offset
			
			# Filter commanded data to time range
			naive_cmd_mask = (naive_cmd_df['sys_time_sec'] >= naive_start_time) & (naive_cmd_df['sys_time_sec'] <= naive_end_time)
			naive_cmd_filtered = naive_cmd_df[naive_cmd_mask]
			naive_cmd_time_sec = naive_cmd_filtered['sys_time_sec'] - naive_start_time
			
			# Filter actual rover data to time range
			rover_naive_mask = (rover_naive_time >= naive_start_time) & (rover_naive_time <= naive_end_time)
			rover_naive_time_filtered = rover_naive_time[rover_naive_mask]
			rover_naive_speeds_filtered = rover_naive_speeds[rover_naive_mask]
			rover_naive_time_sec = rover_naive_time_filtered - naive_start_time
			
			# Plot commanded vs actual linear velocity
			ax1_left.plot(rover_naive_time_sec, rover_naive_speeds_filtered, 'b-', linewidth=2, alpha=0.8, label='Actual Speed')
			ax1_right.plot(naive_cmd_time_sec, naive_cmd_filtered['linear_x'], 'r-', linewidth=2, alpha=0.8, label='Commanded Linear X')
			ax1_left.set_xlabel('Time (seconds)')
			ax1_left.set_ylabel('Actual Speed (m/s)', color='b')
			ax1_right.set_ylabel('Commanded Velocity (m/s)', color='r')
			ax1_left.set_title('Naive Path: Linear Velocity (150-217s)')
			ax1_left.grid(True, alpha=0.3)
			ax1_left.tick_params(axis='y', labelcolor='b')
			ax1_right.tick_params(axis='y', labelcolor='r')
			ax1_left.legend(loc='upper left')
			ax1_right.legend(loc='upper right')
			
		
		# Process safe path
		if os.path.exists(safe_cmd_file) and os.path.exists(rover_safe_path_file):
			safe_cmd_df = pd.read_csv(safe_cmd_file)
			rover_safe_df = pd.read_csv(rover_safe_path_file)
			
			# Convert GPS to local coordinates for actual path
			rover_safe_lon_ref = rover_safe_df['longitude'].iloc[0]
			rover_safe_lat_ref = rover_safe_df['latitude'].iloc[0]
			xs = (rover_safe_df['longitude'] - rover_safe_lon_ref) * 111320 * np.cos(np.radians(rover_safe_lat_ref))
			ys = (rover_safe_df['latitude'] - rover_safe_lat_ref) * 110574
			rover_safe_x_local, rover_safe_y_local = rotate_points(xs, ys, 135.0)
			
			# Calculate actual speed with moving average
			rover_safe_time = rover_safe_df['sec'] + rover_safe_df['nanosec'] * 1e-9
			rover_safe_distances = np.sqrt(np.diff(rover_safe_x_local)**2 + np.diff(rover_safe_y_local)**2)
			rover_safe_time_diffs = np.diff(rover_safe_time)
			rover_safe_speeds_raw = rover_safe_distances / rover_safe_time_diffs
			rover_safe_speeds = np.convolve(rover_safe_speeds_raw, np.ones(window_size)/window_size, mode='same')
			rover_safe_speeds = np.append(rover_safe_speeds, rover_safe_speeds[-1])
			
			# Set specific time range for safe path: 25s to 122.5s (relative to path start)
			safe_path_start_time = safe_cmd_df['sys_time_sec'].iloc[0]
			safe_start_offset = 25.0
			safe_end_offset = 122.5
			safe_start_time = safe_path_start_time + safe_start_offset
			safe_end_time = safe_path_start_time + safe_end_offset
			
			# Filter commanded data to time range
			safe_cmd_mask = (safe_cmd_df['sys_time_sec'] >= safe_start_time) & (safe_cmd_df['sys_time_sec'] <= safe_end_time)
			safe_cmd_filtered = safe_cmd_df[safe_cmd_mask]
			safe_cmd_time_sec = safe_cmd_filtered['sys_time_sec'] - safe_start_time
			
			# Filter actual rover data to time range
			rover_safe_mask = (rover_safe_time >= safe_start_time) & (rover_safe_time <= safe_end_time)
			rover_safe_time_filtered = rover_safe_time[rover_safe_mask]
			rover_safe_speeds_filtered = rover_safe_speeds[rover_safe_mask]
			rover_safe_time_sec = rover_safe_time_filtered - safe_start_time
			
			# Plot commanded vs actual linear velocity
			ax2_left.plot(rover_safe_time_sec, rover_safe_speeds_filtered, 'b-', linewidth=2, alpha=0.8, label='Actual Speed')
			ax2_right.plot(safe_cmd_time_sec, safe_cmd_filtered['linear_x'], 'r-', linewidth=2, alpha=0.8, label='Commanded Linear X')
			ax2_left.set_xlabel('Time (seconds)')
			ax2_left.set_ylabel('Actual Speed (m/s)', color='b')
			ax2_right.set_ylabel('Commanded Velocity (m/s)', color='r')
			ax2_left.set_title('Safe Path: Linear Velocity (25-122.5s)')
			ax2_left.grid(True, alpha=0.3)
			ax2_left.tick_params(axis='y', labelcolor='b')
			ax2_right.tick_params(axis='y', labelcolor='r')
			ax2_left.legend(loc='upper left')
			ax2_right.legend(loc='upper right')
		
		plt.tight_layout()
		plt.savefig(os.path.join(_GENERATE_FIG_DIR, 'speed_analysis.pdf'), dpi=300, bbox_inches='tight')
		plt.savefig(os.path.join(_GENERATE_FIG_DIR, 'speed_analysis.png'), dpi=300, bbox_inches='tight')
		# plt.show()
		
	except Exception as e:
		print(f"Error in speed analysis: {e}")

def ws25_risk_map():
	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_213437_Plaster_trot/'
	# filename = '2024-09-11_213437_Plaster_trot.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_173850_Sand_loose_trot/'
	# filename = '2024-09-11_173850_Sand_loose_trot.csv'
	# manualClipPath = folderpath + 'ManualClip/2024-09-11_173850_LEG0.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_174413_Sand_loose_trot/'
	# filename = '2024-09-11_174413_Sand_loose_trot.csv'
	# manualClipPath = folderpath + 'ManualClip/2024-09-11_174413_LEG0.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_183227_Sand_loose_trot/'
	# filename = '2024-09-11_183227_Sand_loose_trot.csv'
	# manualClipPath = folderpath + 'ManualClip/2024-09-11_183227_LEG0.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_184800_Sand_loose_trot/'
	# filename = '2024-09-11_184800_Sand_loose_trot.csv'
	# manualClipPath = folderpath + 'ManualClip/2024-09-11_184800_LEG0.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_184800_Sand_loose_trot/'
	# filename = '2024-09-11_184800_Sand_loose_trot.csv'
	# manualClipPath = folderpath + 'ManualClip/2024-09-11_184800_LEG0.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-09-11_190006_Sand_loose_trot/'
	# lowlevelname = '2024-09-11_190006_Sand_loose_trot.csv'
	# highlevelName = '2024-09-11_190006_Sand_loose_trot_highlevel.csv'

	# field trot data
	# folderpath = '../../Odometry/data/log00-20/'
	# lowlevelname = 'log00-20.csv'
	# highlevelName = 'log01-202829_highlevel.csv'

	# field crawl data
	# folderpath = '../../Odometry/data/2024-06-20x001_Loc3bpath1flaga1trial1/'
	# lowlevelname = 'log00-17.csv'
	# highlevelName = 'log01-173703_highlevel.csv'

	# Resolve data directory relative to this script so CWD doesn't matter
	_script_dir = os.path.dirname(__file__)
	folderpath = os.path.normpath(os.path.join(_script_dir, '..', 'data', 'WS25', '2025-08-05_061231_Ws25_aug_5_loc_1d-1_t1')) + os.sep
	lowlevelname = '2025-08-05_061231_Ws25_aug_5_loc_1d-1_t1.csv'
	highlevelName = '2025-08-05_061231_Ws25_aug_5_loc_1d-1_t1_highlevel.csv'

	# folderpath = '../data/GaitSpeedExperiment/2024-08-30_144614_Sand_loose_crawl/'
	# lowlevelname = '2024-08-30_144614_Sand_loose_crawl.csv'
	# highlevelName = '2024-08-30_144614_Sand_loose_crawl_highlevel.csv'

	stiffness_map = StiffnessMap(folderpath, lowlevelname, highlevelName)
	stiffness_map.crawl_plot_flag = False
	stiffness_map.trot_plot_flag = False
	stiffness_map.trotStiffnessGen()
	stiffness_map.crawlStiffnessGen()
	stiffness_map.exportStiffnessMap()

	# GPR map
	stiffness_map.gps2local()

	# Import data
	x_all = stiffness_map.x_local_leg0[:642]
	y_all = stiffness_map.y_local_leg0[:642]
	stiffness_all = stiffness_map.step_stiffness_leg0[:642]
	r2_all = stiffness_map.step_r2_leg0[:642]

	# For stiffness fitting: use filtered data (R² > 0.2)
	x_filtered, y_filtered, stiffness_filtered, r2_filtered = data_r2_filter(x_all, y_all, stiffness_all, r2_all, 0.6)

	# Define range for interpolation (use all data for range)
	x_range = [x_all.min(), x_all.max()]
	y_range = [y_all.min(), y_all.max()]

	# Generate stiffness plot
	# Initialize GPRInterpolation with filtered data
	gpr_model_stiffness = GPRInterpolation(x_filtered, y_filtered, stiffness_filtered/100.0/12.0)

	# Execute interpolation
	z_pred_stiffness, z_std_stiffness = gpr_model_stiffness.execute_interpolation(x_range, y_range)
	print("Interpolated stiffness values:\n", z_pred_stiffness)
	print("\nUncertainty (standard deviation):\n", z_std_stiffness)

	# Create stiffness plot
	fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))

	# Use custom RedPurpleBlue colormap for stiffness plot
	colors = [
		(255/255, 102/255, 102/255),   # #FF6666 – Stronger red-pink
		(255/255, 187/255,  90/255),   # #FFBB5A – Deeper orange-yellow
		( 36/255, 100/255, 255/255),   # #56B4E9 – Vivid sky blue
	]
	stiffness_cmap = LinearSegmentedColormap.from_list("RedPurpleBlue", colors, N=256)

	im1 = ax1.imshow(z_pred_stiffness, cmap=stiffness_cmap, extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
	ax1.set_xlim(x_range)
	ax1.set_ylim(y_range)
	ax1.set_title('Predicted Stiffness')
	fig.colorbar(im1, ax=ax1, label='Stiffness (N/cm³)')
	# Add ALL sample points as markers
	ax1.scatter(x_all, y_all, c='red', s=8, alpha=0.7, label='All Data Points')
	ax1.legend()
	ax1.set_xlabel('X (m)')
	ax1.set_ylabel('Y (m)')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "stiffness_map.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "stiffness_map.eps"), format='eps', dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "stiffness_map.pdf"), format='pdf', dpi=300, bbox_inches='tight')
	plt.close(fig)

	# Generate R2 plot
	# Use ALL data points for R2 fitting
	x_r2 = x_all
	y_r2 = y_all
	r2_all_data = r2_all
	
	# Initialize GPRInterpolation for R2 with all data
	gpr_model_r2 = GPRInterpolation(x_r2, y_r2, r2_all_data)

	# Execute interpolation for R2
	z_pred_r2, z_std_r2 = gpr_model_r2.execute_interpolation(x_range, y_range)
	print("Interpolated R2 values:\n", z_pred_r2)

	# Create R2 plot
	fig, ax2 = plt.subplots(1, 1, figsize=(6, 5))

	# Use the same custom RedPurpleBlue colormap for R2 plot
	im2 = ax2.imshow(z_pred_r2, cmap=stiffness_cmap, extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
	ax2.set_xlim(x_range)
	ax2.set_ylim(y_range)
	ax2.set_title('Predicted R²')
	fig.colorbar(im2, ax=ax2, label='R²')
	# Add ALL sample points as markers
	ax2.scatter(x_all, y_all, c='red', s=8, alpha=0.7, label='All Data Points')
	
	# Load and display planned paths for R2 plot
	try:
		# Load naive path
		naive_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'path_naive.csv')
		if os.path.exists(naive_path_file):
			naive_path_df = pd.read_csv(naive_path_file)
			nx, ny = rotate_points(naive_path_df['x'].values, naive_path_df['y'].values, 135.0)
			ax2.plot(nx, ny, 'k--', linewidth=2, alpha=0.8, label='Naive Path')
		
		# Load safe path
		safe_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'path_safe.csv')
		if os.path.exists(safe_path_file):
			safe_path_df = pd.read_csv(safe_path_file)
			sx, sy = rotate_points(safe_path_df['x'].values, safe_path_df['y'].values, 135.0)
			ax2.plot(sx, sy, 'g-', linewidth=2, alpha=0.8, label='Safe Path')
		
		# Load and display actual rover paths with speed coloring
		rover_naive_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path.csv')
		rover_safe_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path.csv')
		naive_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path_cmd_vel.csv')
		safe_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path_cmd_vel.csv')
		
		# Calculate speeds for both paths
		all_speeds = []
		rover_naive_speeds = None
		rover_safe_speeds = None
		
		if os.path.exists(rover_naive_path_file) and os.path.exists(naive_cmd_file):
			rover_naive_df = pd.read_csv(rover_naive_path_file)
			naive_cmd_df = pd.read_csv(naive_cmd_file)
			# Convert GPS to local coordinates using rover's own start point as reference
			rover_naive_lon_ref = rover_naive_df['longitude'].iloc[0]
			rover_naive_lat_ref = rover_naive_df['latitude'].iloc[0]
			xn = (rover_naive_df['longitude'] - rover_naive_lon_ref) * 111320 * np.cos(np.radians(rover_naive_lat_ref))
			yn = (rover_naive_df['latitude'] - rover_naive_lat_ref) * 110574
			rover_naive_x_local, rover_naive_y_local = rotate_points(xn, yn, 135.0)
			
			# Calculate speed for each segment with moving average
			rover_naive_time = rover_naive_df['sec'] + rover_naive_df['nanosec'] * 1e-9
			rover_naive_distances = np.sqrt(np.diff(rover_naive_x_local)**2 + np.diff(rover_naive_y_local)**2)
			rover_naive_time_diffs = np.diff(rover_naive_time)
			rover_naive_speeds_raw = rover_naive_distances / rover_naive_time_diffs
			
			# Apply moving average (window size = 5)
			window_size = 5
			rover_naive_speeds = np.convolve(rover_naive_speeds_raw, np.ones(window_size)/window_size, mode='same')
			rover_naive_speeds = np.append(rover_naive_speeds, rover_naive_speeds[-1])  # Add last speed for plotting
			all_speeds.extend(rover_naive_speeds)
		
		if os.path.exists(rover_safe_path_file) and os.path.exists(safe_cmd_file):
			rover_safe_df = pd.read_csv(rover_safe_path_file)
			safe_cmd_df = pd.read_csv(safe_cmd_file)
			# Convert GPS to local coordinates using rover's own start point as reference
			rover_safe_lon_ref = rover_safe_df['longitude'].iloc[0]
			rover_safe_lat_ref = rover_safe_df['latitude'].iloc[0]
			xs = (rover_safe_df['longitude'] - rover_safe_lon_ref) * 111320 * np.cos(np.radians(rover_safe_lat_ref))
			ys = (rover_safe_df['latitude'] - rover_safe_lat_ref) * 110574
			rover_safe_x_local, rover_safe_y_local = rotate_points(xs, ys, 135.0)
			
			# Calculate speed for each segment with moving average
			rover_safe_time = rover_safe_df['sec'] + rover_safe_df['nanosec'] * 1e-9
			rover_safe_distances = np.sqrt(np.diff(rover_safe_x_local)**2 + np.diff(rover_safe_y_local)**2)
			rover_safe_time_diffs = np.diff(rover_safe_time)
			rover_safe_speeds_raw = rover_safe_distances / rover_safe_time_diffs
			
			# Apply moving average (window size = 5)
			rover_safe_speeds = np.convolve(rover_safe_speeds_raw, np.ones(window_size)/window_size, mode='same')
			rover_safe_speeds = np.append(rover_safe_speeds, rover_safe_speeds[-1])  # Add last speed for plotting
			all_speeds.extend(rover_safe_speeds)
		
		# Determine common speed range for both paths
		if all_speeds:
			speed_min = np.min(all_speeds)
			speed_max = np.max(all_speeds)
		else:
			speed_min, speed_max = 0, 1
		
		# Plot both paths with same colormap and scale
		if rover_naive_speeds is not None:
			scatter_naive = ax2.scatter(rover_naive_x_local, rover_naive_y_local, c=rover_naive_speeds, 
			                          cmap='plasma', s=20, alpha=0.8, vmin=speed_min, vmax=speed_max,
			                          label='Actual Rover Naive Path (Speed)')
		
		if rover_safe_speeds is not None:
			scatter_safe = ax2.scatter(rover_safe_x_local, rover_safe_y_local, c=rover_safe_speeds, 
			                         cmap='plasma', s=20, alpha=0.8, vmin=speed_min, vmax=speed_max,
			                         label='Actual Rover Safe Path (Speed)')
		
		# Add colorbar for speed
		if all_speeds:
			cbar = fig.colorbar(scatter_naive if rover_naive_speeds is not None else scatter_safe, ax=ax2, label='Speed (m/s)')
		
		# Add start and end markers
		if os.path.exists(naive_path_file):
			ax2.plot(naive_path_df['x'].iloc[0], naive_path_df['y'].iloc[0], 'go', markersize=8, label='Start')
			ax2.plot(naive_path_df['x'].iloc[-1], naive_path_df['y'].iloc[-1], 'ro', markersize=8, label='End')
		
		
	except Exception as e:
		print(f"Warning: Could not load path files for R2 plot: {e}")
	
	ax2.legend()
	ax2.set_xlabel('X (m)')
	ax2.set_ylabel('Y (m)')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "r2_map.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "r2_map.eps"), format='eps', dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "r2_map.pdf"), format='pdf', dpi=300, bbox_inches='tight')
	plt.close(fig)
	
	# rover traversal risk
	# scaling factor
	# there's 1.94x difference between crawl and trot
	toe_area = 6 * 1.94
	stiffness_for_torque = stiffness_filtered / 100.0 / toe_area
	zeta = stiffness_for_torque * 0.8
	# rover params
	roverweight = 18.55
	# R and ell in cm
	R = 13.97
	# ell = 8.0772
	ell = 1.0
	payload = 0.0
	effective_weight = 0.25 * (roverweight + payload) * 9.81 / R / R / ell / zeta
	risk_metric = 'torque'
	if risk_metric == 'strength':
		risk_value = stiffness_for_torque
	else:
		wheel_risk_model = WheelRiskModel(risk_metric)
		risk_value = np.zeros(len(zeta), dtype=float)
		for i in range(len(stiffness_for_torque)):
			risk_value[i] = wheel_risk_model.calculate_risk(effective_weight[i])
		if risk_metric == 'torque':
			risk_value = risk_value * 0.25 * (roverweight + payload) * 9.81 * R / 100.0
	# Initialize GPRInterpolation with filtered data
	gpr_model = GPRInterpolation(x_filtered, y_filtered, risk_value)

	# Execute interpolation
	z_pred, z_std = gpr_model.execute_interpolation(x_range, y_range)
	# print("Interpolated values:\n", z_pred)
	# print("\nUncertainty (standard deviation):\n", z_std)

	# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
	fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))

	# Use the same middle jet colormap as the 3D stacked plot
	cmap = plt.get_cmap('jet')
	start, end = 0.05, 0.95
	N = 256
	colors = cmap(np.linspace(start, end, N))
	middle_cmap = LinearSegmentedColormap.from_list('jet_middle', colors)

	im1 = ax1.imshow(z_pred, cmap=middle_cmap, extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
	ax1.set_xlim(x_range)
	ax1.set_ylim(y_range)
	if risk_metric == 'strength':
		ax1.set_title('Predicted Strength')
		fig.colorbar(im1, ax=ax1, label='Terrain Strength (N/cm³)')
	elif risk_metric == 'slippage':
		ax1.set_title('Predicted Slippage')
		fig.colorbar(im1, ax=ax1, label='Slippage')
	elif risk_metric == 'torque':
		ax1.set_title('Axle torque')
		fig.colorbar(im1, ax=ax1, label='Torque (Nm)')
	elif risk_metric == 'mu':
		ax1.set_title('Work per Distance')
		fig.colorbar(im1, ax=ax1, label='Work')
	
	# Add ALL sample points as markers
	# ax1.scatter(x_all, y_all, c='red', s=8, alpha=0.7, label='All Data Points')
	
	# Load and display planned paths for torque plot
	if risk_metric == 'torque':
		try:
			# Load naive path
			naive_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'path_naive.csv')
			if os.path.exists(naive_path_file):
				naive_path_df = pd.read_csv(naive_path_file)
				nx, ny = rotate_points(naive_path_df['x'].values, naive_path_df['y'].values, 135.0)
				ax1.plot(nx, ny, 'k--', linewidth=2, alpha=0.8, label='Naive Path')
			
			# Load safe path
			safe_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'path_safe.csv')
			if os.path.exists(safe_path_file):
				safe_path_df = pd.read_csv(safe_path_file)
				sx, sy = rotate_points(safe_path_df['x'].values, safe_path_df['y'].values, 135.0)
				ax1.plot(sx, sy, 'g-', linewidth=2, alpha=0.8, label='Safe Path')
			
			# Load and display actual rover paths with speed coloring
			rover_naive_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path.csv')
			rover_safe_path_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path.csv')
			naive_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_naive_path_cmd_vel.csv')
			safe_cmd_file = os.path.join(_PROJECT_ROOT, 'data', 'WS25', 'pathplanning', 'rover_safe_path_cmd_vel.csv')
			
			# Calculate speeds for both paths
			all_speeds = []
			rover_naive_speeds = None
			rover_safe_speeds = None
			
			if os.path.exists(rover_naive_path_file) and os.path.exists(naive_cmd_file):
				rover_naive_df = pd.read_csv(rover_naive_path_file)
				naive_cmd_df = pd.read_csv(naive_cmd_file)
				# Convert GPS to local coordinates using rover's own start point as reference
				rover_naive_lon_ref = rover_naive_df['longitude'].iloc[0]
				rover_naive_lat_ref = rover_naive_df['latitude'].iloc[0]
				xn = (rover_naive_df['longitude'] - rover_naive_lon_ref) * 111320 * np.cos(np.radians(rover_naive_lat_ref))
				yn = (rover_naive_df['latitude'] - rover_naive_lat_ref) * 110574
				rover_naive_x_local, rover_naive_y_local = rotate_points(xn, yn, 135.0)
				
				# Calculate speed for each segment with moving average
				rover_naive_time = rover_naive_df['sec'] + rover_naive_df['nanosec'] * 1e-9
				rover_naive_distances = np.sqrt(np.diff(rover_naive_x_local)**2 + np.diff(rover_naive_y_local)**2)
				rover_naive_time_diffs = np.diff(rover_naive_time)
				rover_naive_speeds_raw = rover_naive_distances / rover_naive_time_diffs
				
				# Apply moving average (window size = 5)
				window_size = 5
				rover_naive_speeds = np.convolve(rover_naive_speeds_raw, np.ones(window_size)/window_size, mode='same')
				rover_naive_speeds = np.append(rover_naive_speeds, rover_naive_speeds[-1])  # Add last speed for plotting
				all_speeds.extend(rover_naive_speeds)
			
			if os.path.exists(rover_safe_path_file) and os.path.exists(safe_cmd_file):
				rover_safe_df = pd.read_csv(rover_safe_path_file)
				safe_cmd_df = pd.read_csv(safe_cmd_file)
				# Convert GPS to local coordinates using rover's own start point as reference
				rover_safe_lon_ref = rover_safe_df['longitude'].iloc[0]
				rover_safe_lat_ref = rover_safe_df['latitude'].iloc[0]
				xs = (rover_safe_df['longitude'] - rover_safe_lon_ref) * 111320 * np.cos(np.radians(rover_safe_lat_ref))
				ys = (rover_safe_df['latitude'] - rover_safe_lat_ref) * 110574
				rover_safe_x_local, rover_safe_y_local = rotate_points(xs, ys, 135.0)
				
				# Calculate speed for each segment with moving average
				rover_safe_time = rover_safe_df['sec'] + rover_safe_df['nanosec'] * 1e-9
				rover_safe_distances = np.sqrt(np.diff(rover_safe_x_local)**2 + np.diff(rover_safe_y_local)**2)
				rover_safe_time_diffs = np.diff(rover_safe_time)
				rover_safe_speeds_raw = rover_safe_distances / rover_safe_time_diffs
				
				# Apply moving average (window size = 5)
				rover_safe_speeds = np.convolve(rover_safe_speeds_raw, np.ones(window_size)/window_size, mode='same')
				rover_safe_speeds = np.append(rover_safe_speeds, rover_safe_speeds[-1])  # Add last speed for plotting
				all_speeds.extend(rover_safe_speeds)
			
			# Determine common speed range for both paths
			if all_speeds:
				speed_min = np.min(all_speeds)
				speed_max = np.max(all_speeds)
			else:
				speed_min, speed_max = 0, 1
			
			# Plot both paths with same colormap and scale
			if rover_naive_speeds is not None:
				scatter_naive = ax1.scatter(rover_naive_x_local, rover_naive_y_local, c=rover_naive_speeds, 
				                          cmap='plasma', s=20, alpha=0.8, vmin=speed_min, vmax=speed_max,
				                          label='Actual Rover Naive Path (Speed)')
			
			if rover_safe_speeds is not None:
				scatter_safe = ax1.scatter(rover_safe_x_local, rover_safe_y_local, c=rover_safe_speeds, 
				                         cmap='plasma', s=20, alpha=0.8, vmin=speed_min, vmax=speed_max,
				                         label='Actual Rover Safe Path (Speed)')
			
			# Add colorbar for speed
			if all_speeds:
				cbar = fig.colorbar(scatter_naive if rover_naive_speeds is not None else scatter_safe, ax=ax1, label='Speed (m/s)')
			
			# Add start and end markers
			if os.path.exists(naive_path_file):
				ax1.plot(naive_path_df['x'].iloc[0], naive_path_df['y'].iloc[0], 'go', markersize=8, label='Start')
				ax1.plot(naive_path_df['x'].iloc[-1], naive_path_df['y'].iloc[-1], 'ro', markersize=8, label='End')
			
			# Add position markers for naive path at specific times (15s, 30s, 45s, 60s from start) - overlay on same plot
			if rover_naive_speeds is not None:
				# Calculate the actual time values: 15s, 30s, 45s, 60s from the start of the naive path time range
				naive_path_start_time = naive_cmd_df['sys_time_sec'].iloc[0]
				naive_15s_absolute_time = naive_path_start_time + 150.0 + 15.0  # 150s offset + 15s
				naive_30s_absolute_time = naive_path_start_time + 150.0 + 30.0  # 150s offset + 30s
				naive_45s_absolute_time = naive_path_start_time + 150.0 + 45.0  # 150s offset + 45s
				naive_60s_absolute_time = naive_path_start_time + 150.0 + 60.0  # 150s offset + 60s
				
				# Find closest time indices in the rover data
				naive_15s_idx = np.argmin(np.abs(rover_naive_time - naive_15s_absolute_time))
				naive_30s_idx = np.argmin(np.abs(rover_naive_time - naive_30s_absolute_time))
				naive_45s_idx = np.argmin(np.abs(rover_naive_time - naive_45s_absolute_time))
				naive_60s_idx = np.argmin(np.abs(rover_naive_time - naive_60s_absolute_time))
				
				# Get positions at those times
				naive_15s_x = rover_naive_x_local[naive_15s_idx]
				naive_15s_y = rover_naive_y_local[naive_15s_idx]
				naive_30s_x = rover_naive_x_local[naive_30s_idx]
				naive_30s_y = rover_naive_y_local[naive_30s_idx]
				naive_45s_x = rover_naive_x_local[naive_45s_idx]
				naive_45s_y = rover_naive_y_local[naive_45s_idx]
				naive_60s_x = rover_naive_x_local[naive_60s_idx]
				naive_60s_y = rover_naive_y_local[naive_60s_idx]
				
				# Plot position markers as diamonds on the same plot (ax1)
				ax1.plot(naive_15s_x, naive_15s_y, 'rD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Naive 15s Position')
				ax1.plot(naive_30s_x, naive_30s_y, 'yD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Naive 30s Position')
				ax1.plot(naive_45s_x, naive_45s_y, 'gD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Naive 45s Position')
				ax1.plot(naive_60s_x, naive_60s_y, 'cD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Naive 60s Position')
			
			# Add position markers for safe path at specific times (12s, 25s, 50s, 75s from start) - overlay on torque map
			if rover_safe_speeds is not None:
				# Calculate the actual time values: 12s, 25s, 50s, 75s from the start of the safe path time range
				safe_path_start_time = safe_cmd_df['sys_time_sec'].iloc[0]
				safe_12s_absolute_time = safe_path_start_time + 25.0 + 12.0  # 25s offset + 12s
				safe_25s_absolute_time = safe_path_start_time + 25.0 + 25.0  # 25s offset + 25s
				safe_50s_absolute_time = safe_path_start_time + 25.0 + 50.0  # 25s offset + 50s
				safe_75s_absolute_time = safe_path_start_time + 25.0 + 75.0  # 25s offset + 75s
				
				# Find closest time indices in the rover data
				safe_12s_idx = np.argmin(np.abs(rover_safe_time - safe_12s_absolute_time))
				safe_25s_idx = np.argmin(np.abs(rover_safe_time - safe_25s_absolute_time))
				safe_50s_idx = np.argmin(np.abs(rover_safe_time - safe_50s_absolute_time))
				safe_75s_idx = np.argmin(np.abs(rover_safe_time - safe_75s_absolute_time))
				
				# Get positions at those times
				safe_12s_x = rover_safe_x_local[safe_12s_idx]
				safe_12s_y = rover_safe_y_local[safe_12s_idx]
				safe_25s_x = rover_safe_x_local[safe_25s_idx]
				safe_25s_y = rover_safe_y_local[safe_25s_idx]
				safe_50s_x = rover_safe_x_local[safe_50s_idx]
				safe_50s_y = rover_safe_y_local[safe_50s_idx]
				safe_75s_x = rover_safe_x_local[safe_75s_idx]
				safe_75s_y = rover_safe_y_local[safe_75s_idx]
				
				# Plot position markers as diamonds on the torque map (ax1)
				ax1.plot(safe_12s_x, safe_12s_y, 'bD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Safe 12s Position')
				ax1.plot(safe_25s_x, safe_25s_y, 'mD', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Safe 25s Position')
				ax1.plot(safe_50s_x, safe_50s_y, 'orange', marker='D', markersize=10, markeredgecolor='black', markeredgewidth=2, label='Safe 50s Position')
				ax1.plot(safe_75s_x, safe_75s_y, 'kD', markersize=10, markeredgecolor='white', markeredgewidth=2, label='Safe 75s Position')
			
		except Exception as e:
			print(f"Warning: Could not load path files: {e}")
	
	ax1.legend()
	ax1.set_xlabel('X (m)')
	ax1.set_ylabel('Y (m)')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.eps"), format='eps', dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(_GENERATE_FIG_DIR, "figure.pdf"), format='pdf', dpi=300, bbox_inches='tight')

	plt.tight_layout()
	# plt.show()
	

if __name__ == "__main__":
	risk_metric = 'slippage'
	# ames_risk_map()
	# ws25_risk_map()
	# ws25_speed_analysis()
	# ws25_uncertainty_map()
	stacked_risk_map(risk_metric)
