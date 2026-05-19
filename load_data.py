import pandas as pd
import numpy as np
from scipy.stats import kurtosis
from pathlib import Path
import re
import os


def compute_signal_features_from_file(df_features : pd.DataFrame ,file_path : str) -> pd.DataFrame:
    
    fp = Path(file_path)

    experiment_id = fp.parent.name
    match_exp = re.match(r"Bearing(\d+)_(\d+)",experiment_id)
    operating_condition_id = match_exp.group(1) 
    run_id = match_exp.group(2)
    source_file = file_path

    match_acq = re.match(r"acc_(\d+)",fp.stem)
    acquisition_index = match_acq.group(1)

    df = pd.read_csv(file_path)
    if df.shape[1] != 6:
        raise ValueError(
            f"Le fichier {file_path} doit contenir 6 colonnes, "
            f"mais il en contient {df.shape[1]}."
        )

    df.columns = [
        "hour",
        "minute",
        "second",
        "microsecond",
        "horizontal_acc",
        "vertical_acc"
    ]

    df["time_seconds"] = (
        df["hour"] * 3600
        + df["minute"] * 60
        + df["second"]
        + df["microsecond"] / 1_000_000
    )

    acquisition_time_seconds = df["time_seconds"].iloc[0]
    acquisition_duration_seconds = df["time_seconds"].iloc[-1] - df["time_seconds"].iloc[0]

    
    h_signal = df["horizontal_acc"]
    v_signal = df["vertical_acc"]
    
    rms_h = np.sqrt(np.mean(h_signal**2))
    rms_v = np.sqrt(np.mean(v_signal**2))
    
    kurtosis_h = kurtosis(h_signal)
    kurtosis_v = kurtosis(v_signal)

    crest_factor_h = np.max(np.abs(h_signal))/rms_h
    crest_factor_v = np.max(np.abs(v_signal))/rms_v

    peak_to_peak_h = np.max(h_signal) - np.min(h_signal)
    peak_to_peak_v = np.max(v_signal) - np.min(v_signal)
    
    standard_deviation_h = np.std(h_signal)
    standard_deviation_v = np.std(v_signal)

    fft_energy_h = np.sum(np.abs(np.fft.rfft(h_signal))**2)
    fft_energy_v = np.sum(np.abs(np.fft.rfft(v_signal))**2)

    row = {
        "experiment_id": experiment_id,
        "operating_condition_id": operating_condition_id,
        "run_id": run_id,
        "acquisition_index" : acquisition_index,
        "source_file": source_file,
        "acquisition_time_seconds" : acquisition_time_seconds,
        "acquisition_duration_seconds" : acquisition_duration_seconds,

        "rms_h": rms_h,
        "rms_v": rms_v,

        "kurtosis_h": kurtosis_h,
        "kurtosis_v": kurtosis_v,

        "crest_factor_h": crest_factor_h,
        "crest_factor_v": crest_factor_v,

        "peak_to_peak_h": peak_to_peak_h,
        "peak_to_peak_v": peak_to_peak_v,

        "standard_deviation_h": standard_deviation_h,
        "standard_deviation_v": standard_deviation_v,

        "fft_energy_h": fft_energy_h,
        "fft_energy_v": fft_energy_v,
    }

    df_features = pd.concat(
        [df_features, pd.DataFrame([row])],
        ignore_index=True
    )

    return df_features


def compute_all_signals(df_features: pd.DataFrame, directory: str, save_file_path : str) -> pd.DataFrame:
    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(f"Le dossier n'existe pas : {directory}")

    # Recherche dans tous les sous-répertoires
    files = sorted(directory_path.rglob("acc_*.csv"))
    print("chargement des fichiers")
    if len(files) == 0:
        raise FileNotFoundError(
            f"Aucun fichier acc_*.csv trouvé dans {directory} ou ses sous-répertoires."
        )

    print(f"{len(files)} fichiers trouvés.")


    for i, file_path in enumerate(files, start=1):
        df_features = compute_signal_features_from_file(df_features, str(file_path))

        if i % 100 == 0:
            print(f"{i}/{len(files)} fichiers traités")
    
    dir_path = "data/csv/"
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print("Répertoire csv créé")

    df_features.to_csv(save_file_path,index=False)

    return df_features



if __name__ == "__main__" :

    # df_learn = pd.DataFrame()
    # df_learn = compute_all_signals(df_learn,"data/learn","data/csv/learn.csv")

    # df_test = pd.DataFrame()
    # df_test = compute_all_signals(df_test,"data/test","data/csv/test.csv")

    df_learn = pd.read_csv("data/csv/learn.csv")

    for index, acquisition in df_learn.head(1).iterrows():
        for col in df_learn.columns :
            print(f"{col} : {acquisition[col]}")
