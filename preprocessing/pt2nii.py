from preprocess import tensor_to_nifti
import nibabel as nib
import torch

mni_affine = nib.load('mni152_template_1mm.nii.gz').affine
tensor = torch.load("data/preprocessed_tensor.pt")
tensor_to_nifti(tensor, 'test.nii.gz', affine=mni_affine)