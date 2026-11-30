import os
from pathlib import Path
from dotenv import load_dotenv
import torch
import torchio as tio
import numpy as np
import ants
import antspynet
from nilearn import datasets
import nibabel as nib
import numpy as np
from monai.transforms.compose import Compose
from monai.transforms.utility.array import EnsureType, CastToType
from monai.transforms.croppad.array import ResizeWithPadOrCrop
from monai.transforms.intensity.array import ScaleIntensity

ants_temp = ants.image_read('mni152_template_1mm.nii.gz')

monai_transforms = Compose([
    ResizeWithPadOrCrop(spatial_size=(128, 128, 128), mode="constant", value=0.0),
    
    ScaleIntensity(minv=0.0, maxv=1.0),
    
    CastToType(dtype=torch.float32),
    EnsureType(track_meta=False)
])

monai_mask_transforms = Compose([
    ResizeWithPadOrCrop(
        spatial_size=(128, 128, 128),
        mode="constant",
        value=0
    ),
    CastToType(dtype=torch.float32),
    EnsureType(track_meta=False)
])

def preprocess(nifti_file):
    # N4 Bias Field Correction
    img = ants.image_read(nifti_file)
    brain_mask = ants.get_mask(img, low_thresh=None, cleanup=2)
    corrected_img = ants.n4_bias_field_correction(img, mask=brain_mask, shrink_factor=4, convergence={'iters': [50, 50, 30, 20], 'tol': 1e-7})

    # Skull Stripping using ANTsPyNet
    prob_mask = antspynet.brain_extraction(corrected_img, modality='t1', verbose=False)
    binary_mask = ants.threshold_image(prob_mask, low_thresh=0.5, high_thresh=1.0, inval=1, outval=0)
    stripped_img = corrected_img * binary_mask

    # Map to MNI152 space using ANTs registration
    reg = ants.registration(fixed=ants_temp, moving=stripped_img, type_of_transform='Affine')
    normalized_img = reg['warpedmovout']
    normalized_mask = ants.apply_transforms(
        fixed=ants_temp,
        moving=binary_mask,
        transformlist=reg['fwdtransforms'],
        interpolator='nearestNeighbor'
    )

    normalized_img = ants.resample_image(
        normalized_img,
        (1.55, 1.55, 1.55),
        use_voxels=False,
        interp_type=1
    )

    normalized_mask = ants.resample_image(
        normalized_mask,
        (1.55, 1.55, 1.55),
        use_voxels=False,
        interp_type=0
    )

    np_img = normalized_img.numpy().astype(np.float32)[None, ...]
    np_mask = normalized_mask.numpy().astype(np.float32)[None, ...]

    tensor = monai_transforms(np_img)
    tensor = tensor.unsqueeze(0)

    mask = monai_mask_transforms(np_mask)
    mask = mask.unsqueeze(0)
    mask = (mask > 0.5).float()

    return tensor, mask

def tensor_to_nifti(tensor: torch.Tensor, output_path: str, affine: np.ndarray = None):
    """
    Converts a 5D PyTorch tensor (1, 1, Depth, Height, Width) back to a .nii.gz file.
    """
    # remove dims and put on cpu
    array_3d = tensor.squeeze().detach().cpu().numpy()
    
    if affine is None:
        affine = np.eye(4)
        
    nifti_img = nib.Nifti1Image(array_3d, affine=affine)
    nib.save(nifti_img, output_path)
    print(f" Saved NIfTI file to: {output_path}")

if __name__ == "__main__":
    patient_directory = Path(r"C:\Users\Owner\Downloads\output_niftis_cn_test") 
    ants_temp = ants.image_read('mni152_template_1mm.nii.gz')
    output_directory = Path('processed_tensors') 
    output_directory.mkdir(parents=True, exist_ok=True)
    
    nifti_files = list(patient_directory.glob('*.nii.gz'))
    print(f" {len(nifti_files)} in {patient_directory.resolve()}")
    
    for idx, nifti_file in enumerate(nifti_files, 1):
        # Skip hidden operating system cache files
        if nifti_file.name.startswith('.'):
            continue
            
        print(f"[{idx}/{len(nifti_files)}] Preprocessing: {nifti_file.name}")
        
        try:
            tensor, mask = preprocess(
                nifti_file=str(nifti_file),
                target_shape=(128, 128, 128)
            )
            
            # Safely strip out the extension to create a clean output name
            clean_stem = nifti_file.name.split('.nii')[0]
            save_path = output_directory / f"{clean_stem}_preprocessed.pt"

            print(tensor.shape)
            print(mask.shape)
            print(tensor.min(), tensor.max())
            print(torch.unique(mask))
            
            # Save the raw tensor array to your disk
            torch.save(tensor, save_path)
            print(f"   Saved successfully! Shape: {tuple(tensor.shape)}")
            
        except Exception as e:
            print(f"Error processing file {nifti_file.name}: {str(e)}")
            continue

        if idx > 10:
            break

    print(f"\n Tensors saved to: {output_directory.resolve()}")

if __name__ == "__main__":
    lesample = preprocess(r"C:\Users\Owner\Downloads\flat_nii_output\137_S_0972_MP-RAGE_20071204150242.nii.gz")
    