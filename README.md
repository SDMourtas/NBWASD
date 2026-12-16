# Enhancing Energy Market Time Series Prediction via a Neutrosophic-Controlled and Bio-Inspired WASD Neural Network

Implementation of the bio-inspired weights-and-structure-determination (WASD) 3-layer feed-forward neural network with a multiplicative bias vector, called BWASD, and of its variant NBW, which adds a Mamdani fuzzy filter producing neutrosophic truth, indeterminacy and falsity degrees. The bias vector is found with the Beetle Antennae Search (BAS) metaheuristic algorithm, the hidden-layer size and the node powers are found with a validation-driven growth procedure, and the output weights are computed in one step with the Moore-Penrose pseudoinverse (direct weight determination, WDD).

The purpose of this package is to present applications on the prediction of energy-market time series. Six series from the Federal Reserve Economic Data (FRED) database are used: three daily series (Crude Oil WTI, Crude Oil Brent, Propane) and three monthly series (LNG Asia/Japan, average electricity price, consumer price index for energy). NBW and BWASD are compared with WASD, linear support vector machine (LSVM), ensemble of Gaussian process regressions (EGPR), ensemble of bagged trees (EBT), a long short-term memory (LSTM) network, a transformer-type network (TRAN), a naive last-value forecast (NLV) and an ARIMA(1,1,1) model (ATSF).

The main article used is the following:
* H. Jerbi, H. Alharbi, L. Ladhar, S. Ben Aoun, T.E. Simos, S.D. Mourtas and V.N. Katsikis, "Enhancing Energy Market Time Series Prediction via a Neutrosophic-Controlled and Bio-Inspired WASD Neural Network", (submitted) 

# Datasets
All series were downloaded from FRED (https://fred.stlouisfed.org) on 23 October 2026.

| Dataset | FRED ID | Series | Frequency |
|---|---|---|---|
| DA1 | DCOILWTICO | Crude Oil Prices: West Texas Intermediate (WTI), Cushing, Oklahoma | Daily |
| DA2 | DCOILBRENTEU | Crude Oil Prices: Brent, Europe | Daily |
| DA3 | DPROPANEMBTX | Propane Prices: Mont Belvieu, Texas | Daily |
| DA4 | PNGASJPUSDM | Global price of Natural Gas, LNG, Asia (Japan) | Monthly |
| DA5 | APU000072610 | Average price: electricity per kWh, U.S. city average | Monthly |
| DA6 | CUSR0000SACE | Consumer Price Index for All Urban Consumers: Energy, U.S. city average, seasonally adjusted | Monthly |

# M-files Description
* Main_NBWASD.m: the main function executing the pipeline across all datasets
* BWASD.m: function for finding the optimal power activation indices, the multiplicative bias (input scaling) vector via BAS, and the algebraic output weights via WDD for the BWASD and NBW networks
* fitness.m: fitness function used by BAS, which returns the validation error of a candidate bias vector
* MWASDT.m: multi-input WASD for time-series (WASD baseline)
* OLAF.m: Output Layer Activation Function
* Qmatrix.m: function for calculating the activation matrix K of the BWASD network
* Qmatrix2.m: function for calculating the activation matrix K of the MWASDT network
* predictN.m: function for recursive multi-step prediction on the test horizon
* neutrosophic_filter.m: function for the neutrosophic fuzzy filter of the NBW network (damping coefficient and bounded forecast step)
* NLC_TS.fis: Mamdani-style neutrosophic inference system configuration file
* Normalization.m: function scaling the input data into the stable boundary interval [-0.5, -0.25]
* LSVM.m: baseline linear support vector machine model
* EGPR.m: baseline ensemble of Gaussian process regressions model
* EBT.m: baseline ensemble of bagged trees model
* LSTM.m: baseline long short-term memory network
* TRAN.m: baseline transformer-type network
* NLV.m: naive last-value forecast, which repeats the last training observation over the test horizon
* ATSF.m: ARIMA(1,1,1) forecast without constant
* error_pred.m: function for calculating performance statistics (RMSE, MAE, MAPE, MASE, TIC and MDA)
* Problem_figures.m: function for generating the experimental tracking and comparative figures
* LICENSE: license of the package

# Settings
* Test horizon: the last Z = 43 observations of the daily series (DA1-DA3) and the last Z = 24 observations of the monthly series (DA4-DA6).
* Training data: 219 daily and 79 monthly observations, split in time order into a fitting part and a validation part with fitting fraction p = 0.75.
* BAS parameters: initial antenna length and step-size factor eta_0 = xi_0 = 5, number of BAS iterations t_max = 15, maximum number of growth steps d_max = 20.
* Bound of the BWASD output layer: kappa = 0.5.
* The WASD baseline is BWASD with the bias vector fixed to ones.
* LSTM and TRAN: Adam optimizer, initial learning rate 0.01, 100 epochs, mini-batch size 20, no hyperparameter tuning.

# Installation
* Unzip the downloaded repository and copy the NBWASD directory to a location, e.g., `/my-directory/NBWASD/`
* Open MATLAB and navigate to `/my-directory/NBWASD/` in the command prompt
* Run `Main_NBWASD` (MATLAB)

# Results
After running the `Main_NBWASD.m` file, the package outputs are the following:
* The selected hidden-layer configuration, the power activation indices N and the bias vector b of BWASD and NBW for each dataset.
* The error measures (RMSE, MAE, MAPE, MASE, TIC and MDA) of all models on the training and test sets.
* The forecasts of all models on the test horizon.
* Graphical illustrations displaying the selection of the number of time delays, the hidden-layer growth error, the BAS search error for the bias, and the test-set forecasts.

# Environment
The NBWASD package has been tested in MATLAB 2025a on Windows 10 64-bit.
To ensure experimental reproducibility across all evaluations, the random number generator is initialized using `rng(0)`.
