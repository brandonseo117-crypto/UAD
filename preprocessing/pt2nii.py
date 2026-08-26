from preprocess import tensor_to_nifti
import nibabel as nib
import torch

mni_affine = nib.load('mni152_template_1mm.nii.gz').affine
tensor = torch.load(r"C:\Users\Owner\Downloads\processed_tensors_cn_train\941_S_4376_MPRAGE_20120330142550_I941_S_4376_preprocessed.pt")
tensor_to_nifti(tensor, 'test.nii.gz', affine=mni_affine)