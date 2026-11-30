import torch
import numpy as np
import os
from pathlib import Path
import pandas as pd

region_names = {
    1: "Frontal Pole",
    2: "Insular Cortex",
    3: "Superior Frontal Gyrus",
    4: "Middle Frontal Gyrus",
    5: "Inferior Frontal Gyrus, pars triangularis",
    6: "Inferior Frontal Gyrus, pars opercularis",
    7: "Precentral Gyrus",
    8: "Temporal Pole",
    9: "Superior Temporal Gyrus, anterior division",
    10: "Superior Temporal Gyrus, posterior division",
    11: "Middle Temporal Gyrus, anterior division",
    12: "Middle Temporal Gyrus, posterior division",
    13: "Middle Temporal Gyrus, temporooccipital part",
    14: "Inferior Temporal Gyrus, anterior division",
    15: "Inferior Temporal Gyrus, posterior division",
    16: "Inferior Temporal Gyrus, temporooccipital part",
    17: "Postcentral Gyrus",
    18: "Superior Parietal Lobule",
    19: "Supramarginal Gyrus, anterior division",
    20: "Supramarginal Gyrus, posterior division",
    21: "Angular Gyrus",
    22: "Lateral Occipital Cortex, superior division",
    23: "Lateral Occipital Cortex, inferior division",
    24: "Intracalcarine Cortex",
    25: "Frontal Medial Cortex",
    26: "Juxtapositional Lobule Cortex",
    27: "Subcallosal Cortex",
    28: "Paracingulate Gyrus",
    29: "Cingulate Gyrus, anterior division",
    30: "Cingulate Gyrus, posterior division",
    31: "Precuneous Cortex",
    32: "Cuneal Cortex",
    33: "Frontal Orbital Cortex",
    34: "Parahippocampal Gyrus, anterior division",
    35: "Parahippocampal Gyrus, posterior division",
    36: "Lingual Gyrus",
    37: "Temporal Fusiform Cortex, anterior division",
    38: "Temporal Fusiform Cortex, posterior division",
    39: "Temporal Occipital Fusiform Cortex",
    40: "Occipital Fusiform Gyrus",
    41: "Frontal Opercular Cortex",
    42: "Central Opercular Cortex",
    43: "Parietal Opercular Cortex",
    44: "Planum Polare",
    45: "Heschl's Gyrus",
    46: "Planum Temporale",
    47: "Supracalcarine Cortex",
    48: "Occipital Pole"
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent

atlas = torch.load(
    PROJECT_ROOT / "region" / "harvard_oxford_cortical_128.pt",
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

df.to_csv("autoencoder6_regional_anomaly_scores.csv", index=False)

print(df.shape)
print(df["Group"].value_counts())
print(df.head())