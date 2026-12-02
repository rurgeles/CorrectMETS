#!/usr/bin/env python3

# METS SN 2496 correction workflow implemented as:
# 1. Read CSV.
# 2. Compute temperature from VtV_tVt​.
# 3. Convert methane voltage to methane concentration (µmol L⁻¹).
# 4. Apply basic filters such as removal of negative depths, 
#    NaN/Inf removal and Duplicate timestamp removal and check
#    Methane finite-values and EOF variance
# 5. Apply EOF filtering. EOF is implemented through a trajectory 
#    matrix (Hankel embedding) followed by PCA (equivalent to Singular 
#    Spectrum Analysis, SSA). The first EOF often captures the 
#    low-frequency methane signal, while higher EOFs contain noise.
# 6. Apply the Newman lag correction (τ=660 s).
# 7. Plot data
# 8. Save a new CSV containing all intermediate products.

# Script by Roger Urgeles (Institut de Ciències del Mar - CSIC)

# Examples
#
# Default settings:
# python mets_process.py input.csv otuput.csv --waterdepth 535
#
# Use a larger EOF window:
# python mets_process.py input.csv otuput.csv --waterdepth 535
# --window 300
#
# Keep the first two EOFs:
# python mets_process.py input.csv otuput.csv --waterdepth 535
# --ncomp 2
#
# Change the sensor lag constant:
# python mets_process.py input.csv otuput.csv --waterdepth 535
# --tau 700

"""
METS methane processing for SN2496

Input CSV columns:
0 = Depth (m)
1 = Time (s)
2 = Temperature voltage (V)
3 = Methane voltage (V)

Output:
- Temperature (°C)
- Methane concentration (µmol/L)
- Smoothed methane concentration
- Lag-corrected methane concentration
- Altitude above seafloor (m)
"""

import argparse
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

# ============================================================
# Calibration constants (METS SN2496)
# ============================================================

# Sensor Parameters 03.08.2021
# A0 = 6.791
# A1 = 4.535
# 
# B0 = 0.409
# B1 = 1.663
# B2 = 0.260
# 
# D = 2.227
# 
# T1 = 22.81
# T2 = -5.40

# Sensor Parameters 02.02.2026

A0 = 7.271
A1 = 3.629

B0 = 0.013
B1 = 1.246
B2 = 0.692

D = 1.783

T1 = 22.77
T2 = -6.03


DEFAULT_TAU = 660.0  # seconds

# ============================================================
# Calibration functions
# ============================================================

def temperature_from_voltage(vt):
    """
    Convert METS temperature voltage to temperature (°C)
    """
    return vt * T1 + T2


def methane_from_voltage(vm, vt):
    """
    Convert methane voltage and temperature voltage
    to methane concentration (µmol/L)
    """

    term_1 = (
        B0
        + B1 * np.exp(-vt / B2)
        )

    term_2 = (
        (1.0 / vm)
        - (1.0 / (A0 - A1 * vt))
    )

    x = term_1 * term_2

    if np.any(x <= 0):
        raise ValueError(
            "Calibration term <= 0 encountered"
        )

    methane = np.exp(D * np.log(x))

    return methane


# ============================================================
# Trajectory matrix
# ============================================================

def build_trajectory_matrix(signal, window):

    n = len(signal)

    if window >= n:
        raise ValueError(
            f"window ({window}) must be smaller than "
            f"signal length ({n})"
        )

    rows = n - window + 1

    X = np.empty((rows, window))

    for i in range(rows):
        X[i] = signal[i:i + window]

    return X


# ============================================================
# EOF / PCA (pure NumPy SVD)
# ============================================================

# EOF stands for Empirical Orthogonal Function.
# In oceanography, meteorology, and geophysics, EOF analysis
# is essentially the same mathematical technique as Principal 
# Component Analysis (PCA), but applied to geophysical fields
# or time series.
#
# Intuition
# Imagine your methane record contains:
#    A slowly varying real methane signal
#    Sensor noise
#    Quantization noise
#    Small fluctuations
# EOF/PCA tries to decompose the record into a set of orthogonal 
# patterns:
# Signal = EOF1 + EOF2 + EOF3 + ...
# where:
# EOF1 explains the largest fraction of variance
# EOF2 explains the second largest fraction
# EOF3 explains the third largest fraction
# etc.

def eof_filter(signal, window=120, n_components=1):

    """
    EOF/PCA filtering via trajectory matrix.

    Parameters
    ----------
    signal : ndarray
        Methane concentration time series.
    window : int
        Embedding window length.
    n_components : int
        Number of EOFs retained.

    Returns
    -------
    filtered : ndarray
        Reconstructed signal.
    explained_variance : float
        Variance explained by retained EOFs.
    """

    signal = np.asarray(signal)

    X = build_trajectory_matrix(signal, window)

    # SVD decomposition
    U, S, VT = np.linalg.svd(
        X,
        full_matrices=False
    )

    # Reconstruct using desired EOFs
    X_rec = np.zeros_like(X)

    n_components = min(
        n_components,
        len(S)
    )
    for k in range(n_components):
        X_rec += np.outer(
            U[:, k] * S[k],
            VT[k, :]
        )

    explained_variance = (
        np.sum(S[:n_components]**2)
        / np.sum(S**2)
        * 100.0
    )

    # Diagonal averaging (Hankelization)

    N = len(signal)

    reconstructed = np.zeros(N)
    counts = np.zeros(N)

    rows, cols = X_rec.shape

    for i in range(rows):
        for j in range(cols):
            reconstructed[i + j] += X_rec[i, j]
            counts[i + j] += 1

    reconstructed /= counts

    return reconstructed, explained_variance


# ============================================================
# Newman lag correction
# ============================================================

def lag_correction(signal, dt, tau):
    """
    Appendix A inverse correction:

    x_n = y_n + (y_{n+1}-y_n)/(1-exp(-dt/tau))

    where:
        y = filtered signal
        x = corrected signal
    """

    signal = np.asarray(signal)

    alpha = 1.0 - np.exp(-dt / tau)

    corrected = np.empty_like(signal)

    corrected[:-1] = (
        signal[:-1]
        + (
            signal[1:]
            - signal[:-1]
        ) / alpha
    )

    corrected[-1] = corrected[-2]

    return corrected


# ============================================================
# Processing
# ============================================================

def process_file(
        infile,
        outfile,
        waterdepth,
        tau=DEFAULT_TAU,
        eof_window=120,
        n_components=1):

    df = pd.read_csv(
        infile,
        header=None
    )
    
    rows_input = len(df)
    cols_input = len(df.columns)

    df.columns = [
        "Depth_m",
        "Time_s",
        "MethaneVoltage_V",
        "TempVoltage_V"
    ]

    # --------------------------------------------------
    # Remove negative depths
    # --------------------------------------------------

    n_before = len(df)

    df = df[df["Depth_m"] >= 0.5].copy()

    removed_depth_samples = (
        n_before - len(df)
    )

    print(
        f"Removed {removed_depth_samples} samples "
        f"with depth < 0.5 m"
    )

    # --------------------------------------------------
    # Remove NaN / Inf
    # --------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "Depth_m",
            "Time_s",
            "MethaneVoltage_V",
            "TempVoltage_V"
        ]
    )

    # --------------------------------------------------
    # Remove duplicate timestamps
    # --------------------------------------------------

    df = df.drop_duplicates(
        subset="Time_s"
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    #---------------------------------------------------

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print(df.head())

    depth = df["Depth_m"].to_numpy()
    altitude = waterdepth - depth
    time = df["Time_s"].to_numpy()
    if np.any(np.diff(time) <= 0):
        print(
            "WARNING: Non-monotonic time axis detected"
        )

    # --------------------------------------------------
    # Vertical velocity
    # --------------------------------------------------

    dzdt = np.gradient(depth, time)

    df["VerticalSpeed_mps"] = dzdt

    df["Stationary"] = np.abs(dzdt) < 0.05

    stationary_samples = int(
        df["Stationary"].sum()
    )

    print(
        f"Stationary samples: "
        f"{stationary_samples}"
    )

    near_bottom = (
        altitude <= 20
    )

    stationary = (
        np.abs(df["VerticalSpeed_mps"]) < 0.05
    )

    df["BottomHold"] = (
        near_bottom & stationary
    )

    bottomhold_samples = int(
        df["BottomHold"].sum()
    )

    print(
        f"BottomHold samples: "
        f"{bottomhold_samples}"
    )

    #---------------------------------------------------

    depth_rate_min = float(dzdt.min())
    depth_rate_max = float(dzdt.max())

    print(
        "Depth rate range:",
        depth_rate_min,
        depth_rate_max
    )

    vm = df["MethaneVoltage_V"].to_numpy()
    vt = df["TempVoltage_V"].to_numpy()

    dt = np.median(np.diff(time))

    # Temperature

    temperature = temperature_from_voltage(vt)

    # Methane concentration

    methane = methane_from_voltage(vm, vt)

    methane_min = float(methane.min())
    methane_max = float(methane.max())

    print(
    f"Methane range: "
    f"{methane_min:.4f} - "
    f"{methane_max:.4f}"
    )

    if np.any(~np.isfinite(methane)):
        raise ValueError(
            "NaN or Inf methane values detected"
    )

    # EOF filter

    methane_eof, variance = eof_filter(
        methane,
        window=eof_window,
        n_components=n_components
    )

    if variance < 80:
        print(
            f"WARNING: EOF variance only "
            f"{variance:.1f}%"
        )

    # Newman correction

    methane_corrected = lag_correction(
        methane_eof,
        dt=dt,
        tau=tau
    )

    # Output

    df["Temperature_degC"] = temperature
    df["Methane_umolL"] = methane
    df["Methane_EOF_umolL"] = methane_eof
    df["Methane_Corrected_umolL"] = methane_corrected
    df["Altitude_m"] = altitude
    
    # --------------------------------------------------
    # Flag EOF edge regions
    # --------------------------------------------------

    edge = eof_window // 2
#    edge = eof_window

    df["EOF_EdgeFlag"] = False

    df.loc[:edge-1, "EOF_EdgeFlag"] = True
    df.loc[len(df)-edge:, "EOF_EdgeFlag"] = True

    eof_flagged_samples = int(
        df["EOF_EdgeFlag"].sum()
    )

    print(
        f"Flagged first and last {edge} samples "
        f"as EOF edge zone"
    )

    df_valid = df[
        ~df["EOF_EdgeFlag"]
    ].copy()

    cols = [
        "Depth_m",
        "Time_s",
        "MethaneVoltage_V",
        "TempVoltage_V",
        "Temperature_degC",
        "Methane_umolL",
        "Methane_EOF_umolL",
        "Methane_Corrected_umolL",
        "Altitude_m",
        "VerticalSpeed_mps",
        "Stationary",
        "BottomHold",
        "EOF_EdgeFlag"
    ]

    df = df[cols]

    df.to_csv(outfile, index=False)

    print(f"Saved: {outfile}")

#    df_valid.to_csv(
#        outfile,
#        index=False
#    )

#    print(
#        f"Saved valid-only data: "
#        f"{outfile}"
#    )

    # --------------------------------------------------
    # Processing report
    # --------------------------------------------------

    report = {
        "InputFile": infile,
        "OutputFile": outfile,

        "RowsInput": int(rows_input),
        "ColumnsInput": int(cols_input),

        "RowsOutput": int(len(df)),
        "ColumnsOutput": int(len(df.columns)),

        "RemovedDepthSamples": int(
            removed_depth_samples
        ),

        "StationarySamples": stationary_samples,
        "BottomHoldSamples": bottomhold_samples,

        "DepthRateMin_mps": depth_rate_min,
        "DepthRateMax_mps": depth_rate_max,

        "MethaneMin_umolL": methane_min,
        "MethaneMax_umolL": methane_max,

        "EOFFlaggedSamples": eof_flagged_samples,

        "EOFVariance_percent": float(
            variance
        ),

        "ProcessingParameters": {
            "Tau_s": float(tau),
            "EOFWindow": int(eof_window),
            "EOFComponents": int(
                n_components
            ),
            "WaterDepth_m": float(
                waterdepth
            ),
            "dt_s": float(dt)
        }
    }

    report_file = outfile.replace(
        ".csv",
        "_report.json"
    )

    with open(report_file, "w") as fp:
        json.dump(
            report,
            fp,
            indent=4
        )

    print(
        f"Report saved: "
        f"{report_file}"
    )


    # ============================================================
    # Methane profile
    # ============================================================

    # --------------------------------------------------
    # Split profile
    # --------------------------------------------------

    idx_bottom = np.argmax(depth)

    # Downcast
    depth_down = depth[:idx_bottom + 1]

    methane_raw_down = methane[:idx_bottom + 1]
    methane_eof_down = methane_eof[:idx_bottom + 1]
    methane_corrected_down = methane_corrected[:idx_bottom + 1]

    # Upcast

#    depth_up = depth[idx_bottom:]

#    methane_raw_up = methane[idx_bottom:]
#    methane_eof_up = methane_eof[idx_bottom:]
#    methane_corrected_up = methane_corrected[idx_bottom:]

    df_up = df.iloc[idx_bottom:].copy()

    df_up = df_up[
        ~df_up["EOF_EdgeFlag"]
    ].copy()

    fig, ax = plt.subplots(figsize=(8,10))

    # --------------------------------------------------
    # Full methane profile plot
    # --------------------------------------------------

    ax.plot(
        df_valid["Methane_umolL"],
        df_valid["Depth_m"],
        label="Raw"
    )

    ax.plot(
        df_valid["Methane_EOF_umolL"],
        df_valid["Depth_m"],
        label="EOF"
    )

    ax.plot(
        df_valid["Methane_Corrected_umolL"],
        df_valid["Depth_m"],
        label="Corrected"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Methane (µmol L$^{-1}$)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Full methane profile")

    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        outfile.replace(".csv", "_full_profile.png"),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # Upcast methane profile plot
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 10))

    ax.plot(
        df_up["Methane_umolL"],
        df_up["Depth_m"],
        label="Raw",
        linewidth=1,
        alpha=0.7
    )

    ax.plot(
        df_up["Methane_EOF_umolL"],
        df_up["Depth_m"],
        label="EOF filtered",
        linewidth=2
    )

    ax.plot(
        df_up["Methane_Corrected_umolL"],
        df_up["Depth_m"],
        label="Lag corrected",
        linewidth=2
    )

    ax.invert_yaxis()

    ax.set_xlabel("Methane concentration (µmol L$^{-1}$)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Upcast methane profile")

    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    plotfile = outfile.replace(
        ".csv",
        "_upcast.png"
    )

    plt.savefig(
        plotfile,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Upcast plot saved: {plotfile}")

    # ============================================================
    # QA/QC time-series plot
    # ============================================================

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        df_valid["Time_s"],
        df_valid["Methane_umolL"],
        label="Raw",
        alpha=0.6,
        linewidth=1
    )

    ax.plot(
        df_valid["Time_s"],
        df_valid["Methane_EOF_umolL"],
        label="EOF filtered",
        linewidth=2
    )

    ax.plot(
        df_valid["Time_s"],
        df_valid["Methane_Corrected_umolL"],
        label="Lag corrected",
        linewidth=2
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Methane concentration (µmol L$^{-1}$)")
    ax.set_title("Methane processing QA/QC")

    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    timeplot = outfile.replace(
        ".csv",
        "_timeseries.png"
    )

    plt.savefig(
        timeplot,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Time-series plot saved: {timeplot}")

    print()
    print("Processing complete")
    print("-------------------")
    print(f"Input file      : {infile}")
    print(f"Output file     : {outfile}")
    print(f"Samples         : {len(df)}")
    print(f"dt              : {dt:.2f} s")
    print(f"Tau             : {tau:.1f} s")
    print(f"EOF window      : {eof_window}")
    print(f"EOF components  : {n_components}")
    print(f"Variance (%)    : {variance:.2f}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="METS methane correction"
    )

    parser.add_argument(
        "input_file",
        help="Input CSV"
    )

    parser.add_argument(
        "output_file",
        help="Output CSV"
    )

    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TAU,
        help="Sensor time constant (s)"
    )

    parser.add_argument(
        "--waterdepth",
        type=float,
        required=True,
        help="Seafloor depth (m)"
    )

    parser.add_argument(
        "--window",
        type=int,
        default=120,
        help="EOF embedding window"
    )

    parser.add_argument(
        "--ncomp",
        type=int,
        default=1,
        help="Number of EOFs retained"
    )

    args = parser.parse_args()

    process_file(
        infile=args.input_file,
        outfile=args.output_file,
        waterdepth=args.waterdepth,
        tau=args.tau,
        eof_window=args.window,
        n_components=args.ncomp
    )
