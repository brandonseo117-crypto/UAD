import torch
import numpy as np
import os
from pathlib import Path
import pandas as pd

region_names = {
    0: "Background",
    1: "Left Cerebral White Matter",
    2: "Left Cerebral Cortex",
    3: "Left Lateral Ventricle",
    4: "Left Thalamus",
    5: "Left Caudate",
    6: "Left Putamen",
    7: "Left Pallidum",
    8: "Brain-Stem",
    9: "Left Hippocampus",
    10: "Left Amygdala",
    11: "Left Accumbens",
    12: "Right Cerebral White Matter",
    13: "Right Cerebral Cortex",
    14: "Right Lateral Ventricle",
    15: "Right Thalamus",
    16: "Right Caudate",
    17: "Right Putamen",
    18: "Right Pallidum",
    19: "Right Hippocampus",
    20: "Right Amygdala",
    21: "Right Accumbens",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent

atlas = torch.load(
    PROJECT_ROOT / "region" / "harvard_oxford_subcortical_128.pt",
    weights_only=True
)

# [1, 128, 128, 128] → [128, 128, 128]
atlas = atlas[0].numpy()

print(atlas.shape)

ad_folder = Path(r"C:\Users\Owner\Downloads\adscores")
mci_folder = Path(r"C:\Users\Owner\Downloads\mciscores")
cn_folder = Path(r"C:\Users\Owner\Downloads\cnscores")
all_results = []
thelist = [ad_folder, mci_folder, cn_folder]

for folder in thelist:
    for idx, file in enumerate(sorted(folder.iterdir())):
        anomaly = torch.load(file, weights_only=False)
        if folder == ad_folder:
            label = "AD"
        elif folder == mci_folder:
            label = "MCI"
        else:
            label = "CN"

        if idx == 0:
            print("Atlas:", atlas.shape)
            print("Anomaly:", anomaly.shape)
        row = {
            "Group": label,
            "Subject": file.stem.split("_")[-1]
        }
        for region_id, region_name in region_names.items():
            region_voxels = anomaly[atlas == region_id]

            if len(region_voxels) > 0:
                row[region_name] = region_voxels.mean().item()
            else:
                row[region_name] = np.nan
                print(f"No voxels found for region: {region_name}")
        all_results.append(row)

df = pd.DataFrame(all_results)

df.to_csv("autoencoder6_subcortical_regional_anomaly_scores.csv", index=False)

print(df.shape)
print(df["Group"].value_counts())
print(df.head())