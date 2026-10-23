# -*- coding: utf-8 -*-
"""
Created on Mon Mar 09 23:51:21 2026

@author: Ali Mehrabifard

Unified data loading for AB (Igonin2020) and Geysers (USGS) catalogs.
Both return the same schema: datetime, x_km, y_km, z_km, mag
"""
import os
import glob
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Unified schema columns
SCHEMA_COLS = ['datetime', 'x_km', 'y_km', 'z_km', 'mag']

# AB catalog column mapping
AB_COORD_COLS = ['Easting (m)', 'Northing (m)', 'Depth (m)']
AB_TIME_COLS  = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'Second']

# Geysers reference centroid (approximate; recomputed from data below)
GEYSERS_LAT0 = 38.82
GEYSERS_LON0 = -122.83


def load_ab_catalog(path: str) -> pd.DataFrame:
    """
    Load the Igonin2020 Beamforming catalog (AB mining site).

    Parameters
    ----------
    path : str
        Full path to Catalog_Igonin2020_Beamforming_mod.csv

    Returns
    -------
    pd.DataFrame  with columns: datetime, x_km, y_km, z_km, mag
                  sorted by datetime, index reset.
    """
    df = pd.read_csv(path)

    # Build datetime from separate time columns
    df['datetime'] = pd.to_datetime({
        'year':   df['Year'].astype(int),
        'month':  df['Month'].astype(int),
        'day':    df['Day'].astype(int),
        'hour':   df['Hour'].astype(int),
        'minute': df['Minute'].astype(int),
        'second': df['Second'].astype(int),
    }, errors='coerce')

    df['x_km'] = df['Easting (m)']  / 1000.0
    df['y_km'] = df['Northing (m)'] / 1000.0
    df['z_km'] = df['Depth (m)']    / 1000.0
    df['mag']  = df['Magnitude Mw']

    out = (df[SCHEMA_COLS]
           .dropna(subset=['datetime', 'mag'])
           .sort_values('datetime')
           .reset_index(drop=True))
    print(f"[AB] Loaded {len(out):,} events  "
          f"Mw [{out.mag.min():.2f}, {out.mag.max():.2f}]  "
          f"{out.datetime.min().date()} -> {out.datetime.max().date()}")
    return out


def load_geysers_catalog(data_dir: str,
                         pattern: str = 'Geysers_USGS_*.csv',
                         full_file: str = 'Geysers_USGS.csv') -> pd.DataFrame:
    """
    Load and merge all yearly Geysers USGS catalog CSV files.
    Falls back to the single full file if yearly splits not found.

    Parameters
    ----------
    data_dir : str  Path to Data/Geysers/
    pattern  : str  Glob pattern for yearly split files.
    full_file: str  Fallback single-file name.

    Returns
    -------
    pd.DataFrame  with columns: datetime, x_km, y_km, z_km, mag
    """
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not files:
        fallback = os.path.join(data_dir, full_file)
        if os.path.exists(fallback):
            files = [fallback]
        else:
            raise FileNotFoundError(
                f"No Geysers files found in {data_dir} matching '{pattern}' or '{full_file}'"
            )

    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_csv(f, parse_dates=['time']))
        except Exception as e:
            print(f"  Warning: could not load {f}: {e}")

    df = (pd.concat(dfs, ignore_index=True)
            .drop_duplicates(subset='time')
            .sort_values('time')
            .reset_index(drop=True))

    df = df.rename(columns={'time': 'datetime'})

    # Project lat/lon -> km using dataset centroid as reference
    lat0 = df['latitude'].median()
    lon0 = df['longitude'].median()
    cos_lat = np.cos(np.radians(lat0))

    df['x_km'] = (df['longitude'] - lon0) * 111.0 * cos_lat
    df['y_km'] = (df['latitude']  - lat0) * 111.0
    df['z_km'] = df['depth']      # already in km for USGS
    df['mag']  = df['mag']

    out = (df[SCHEMA_COLS]
           .dropna(subset=['datetime', 'mag'])
           .sort_values('datetime')
           .reset_index(drop=True))
    print(f"[Geysers] Loaded {len(out):,} events from {len(files)} file(s)  "
          f"mag [{out.mag.min():.2f}, {out.mag.max():.2f}]  "
          f"{out.datetime.min().date()} -> {out.datetime.max().date()}")
    return out


def load_dataset(name: str,
                 data_root: str = 'Data') -> pd.DataFrame:
    """
    Convenience wrapper.

    Parameters
    ----------
    name      : 'AB' or 'Geysers'
    data_root : root data directory
    """
    name = name.upper()
    if name == 'AB':
        path = os.path.join(data_root, 'AB', 'Catalog_Igonin2020_Beamforming_mod.csv')
        return load_ab_catalog(path)
    elif name == 'GEYSERS':
        return load_geysers_catalog(os.path.join(data_root, 'Geysers'))
    else:
        raise ValueError(f"Unknown dataset '{name}'. Choose 'AB' or 'Geysers'.")


def temporal_split(df: pd.DataFrame,
                   train_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict time-based 70/30 split (no leakage)."""
    n = len(df)
    split_idx = int(n * train_ratio)
    split_date = df['datetime'].iloc[split_idx]
    train = df[df['datetime'] <= split_date].copy()
    test  = df[df['datetime'] >  split_date].copy()
    print(f"  Train: {len(train):,} events  ({train.datetime.min().date()} -> {train.datetime.max().date()})")
    print(f"  Test:  {len(test):,} events  ({test.datetime.min().date()} -> {test.datetime.max().date()})")
    return train, test
