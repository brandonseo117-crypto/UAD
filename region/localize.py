import ants
import nibabel as nib
from nilearn import datasets
import numpy as np
import torch


MNI_TEMPLATE_PATH = "mni152_template_1mm.nii.gz"

OUTPUT_ATLAS_PT = "harvard_oxford_cortical_128.pt"
OUTPUT_ATLAS_NIFTI = "harvard_oxford_cortical_128.nii.gz"

TARGET_SHAPE = (128, 128, 128)

ATLAS_NAME = "cort-maxprob-thr25-1mm"
atlas = datasets.fetch_atlas_harvard_oxford(ATLAS_NAME)

print("\nAtlas file:")
print(atlas.maps)

print("\nNumber of labels:", len(atlas.labels))

for i, label in enumerate(atlas.labels):
    print(f"{i:2d}: {label}")

atlas_path = "harvard_oxford_cortical.nii.gz"

nib.save(atlas.maps, atlas_path)


atlas_img = ants.image_read(atlas_path)
ants_temp = ants.image_read(MNI_TEMPLATE_PATH)

print("\nOriginal atlas:")
print("Shape:", atlas_img.shape)
print("Spacing:", atlas_img.spacing)
print("Origin:", atlas_img.origin)
print("Direction:")
print(atlas_img.direction)

print("\nMNI template:")
print("Shape:", ants_temp.shape)
print("Spacing:", ants_temp.spacing)
print("Origin:", ants_temp.origin)
print("Direction:")
print(ants_temp.direction)

print("\n" + "=" * 60)
print("=" * 60)

# interp_type=0 = nearest neighbor

atlas_mni = ants.resample_image_to_target(
    atlas_img,
    ants_temp,
    interp_type=0
)

print("\nAtlas after matching MNI template:")
print("Shape:", atlas_mni.shape)
print("Spacing:", atlas_mni.spacing)
print("Origin:", atlas_mni.origin)
print("Direction:")
print(atlas_mni.direction)


# atlas labels
atlas_mni_np = atlas_mni.numpy()

atlas_mni_np = np.rint(atlas_mni_np).astype(np.int16)

print("\nUnique labels after MNI alignment:")

unique_mni = np.unique(atlas_mni_np)

print(unique_mni)

atlas_mni = ants.from_numpy(
    atlas_mni_np,
    origin=atlas_mni.origin,
    spacing=atlas_mni.spacing,
    direction=atlas_mni.direction
)

# resampling
print("\n" + "=" * 60)
print("=" * 60)

atlas_155 = ants.resample_image(
    atlas_mni,
    (1.55, 1.55, 1.55),
    use_voxels=False,
    interp_type=0
)

print("\nAtlas after 1.55 mm resampling:")
print("Shape:", atlas_155.shape)
print("Spacing:", atlas_155.spacing)
print("Origin:", atlas_155.origin)
print("Direction:")
print(atlas_155.direction)

atlas_155_np = atlas_155.numpy()

atlas_155_np = np.rint(atlas_155_np).astype(np.int16)

unique_155 = np.unique(atlas_155_np)

print("\nUnique labels after 1.55 mm resampling:")
print(unique_155)


invalid_labels = unique_155[
    (unique_155 < 0) |
    (unique_155 >= len(atlas.labels))
]

if len(invalid_labels) > 0:

    print("\nINVALID LABELS FOUND:")
    print(invalid_labels)

    raise RuntimeError(
        "Atlas contains invalid region IDs."
    )

print("\nAll atlas labels are valid.")


def center_crop_or_pad(array, target_shape):

    result = np.zeros(
        target_shape,
        dtype=array.dtype
    )

    source_slices = []
    target_slices = []

    for current, target in zip(
        array.shape,
        target_shape
    ):

        if current >= target:

            start = (current - target) // 2

            end = start + target

            source_slices.append(
                slice(start, end)
            )

            target_slices.append(
                slice(0, target)
            )

        else:

            source_slices.append(
                slice(0, current)
            )

            start = (target - current) // 2

            end = start + current

            target_slices.append(
                slice(start, end)
            )

    result[
        tuple(target_slices)
    ] = array[
        tuple(source_slices)
    ]

    return result


print("\n" + "=" * 60)
print("=" * 60)

atlas_128 = center_crop_or_pad(
    atlas_155_np,
    TARGET_SHAPE
)

atlas_128 = atlas_128.astype(np.int16)

unique_final = np.unique(atlas_128)

print("\nFinal atlas:")
print("Shape:", atlas_128.shape)

print("\nFinal labels:")
print(unique_final)


# Check shape

if atlas_128.shape != TARGET_SHAPE:

    raise RuntimeError(
        f"Wrong final shape: {atlas_128.shape}"
    )


# Check labels

invalid_final = unique_final[
    (unique_final < 0) |
    (unique_final >= len(atlas.labels))
]

if len(invalid_final) > 0:

    raise RuntimeError(
        f"Final atlas contains invalid labels: "
        f"{invalid_final}"
    )


# Check integer dtype

if not np.issubdtype(
    atlas_128.dtype,
    np.integer
):

    raise RuntimeError(
        "Final atlas is not integer-valued."
    )


print("\n✓ Shape is correct")
print("✓ Labels are integers")
print("✓ All labels are valid")
print("✓ Atlas is ready for regional anomaly analysis")

# count voxel counts

for region_id in unique_final:

    region_id = int(region_id)

    if region_id >= len(atlas.labels):

        name = "UNKNOWN"

    else:

        name = atlas.labels[region_id]

    count = np.sum(
        atlas_128 == region_id
    )

    print(
        f"{region_id:2d} | "
        f"{name:<55} | "
        f"{count:,} voxels"
    )


# Final tensor shape: [1, 128, 128, 128]
# This corresponds to: [channel, depth, height, width]

atlas_tensor = torch.from_numpy(
    atlas_128
).unsqueeze(0)


print("\nPyTorch atlas shape:")
print(atlas_tensor.shape)

print("PyTorch dtype:")
print(atlas_tensor.dtype)


torch.save(
    atlas_tensor,
    OUTPUT_ATLAS_PT
)

print("\nSaved torch atlas:")
print(OUTPUT_ATLAS_PT)


current_shape = np.array(
    atlas_155.shape
)

target_shape = np.array(
    TARGET_SHAPE
)

# Number of voxels cropped from the beginning
crop_start = np.maximum(
    (current_shape - target_shape) // 2,
    0
)

direction = np.array(
    atlas_155.direction
)

spacing = np.array(
    atlas_155.spacing
)

origin = np.array(
    atlas_155.origin
)

new_origin = (
    origin
    + direction.dot(
        crop_start * spacing
    )
)


atlas_final = ants.from_numpy(
    atlas_128,
    origin=tuple(new_origin),
    spacing=tuple(spacing),
    direction=direction
)

# nifti save
ants.image_write(
    atlas_final,
    OUTPUT_ATLAS_NIFTI
)

print("\nSaved NIfTI atlas:")
print(OUTPUT_ATLAS_NIFTI)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)

print(
    "\nAtlas:",
    ATLAS_NAME
)

print(
    "Final shape:",
    atlas_128.shape
)

print(
    "Final spacing:",
    atlas_final.spacing
)

print(
    "Final labels:",
    len(unique_final)
)

print(
    "\nPyTorch file:",
    OUTPUT_ATLAS_PT
)

print(
    "NIfTI file:",
    OUTPUT_ATLAS_NIFTI
)

print(
    "\nYou can now use atlas_tensor / atlas_128 "
    "to calculate regional anomaly scores."
)