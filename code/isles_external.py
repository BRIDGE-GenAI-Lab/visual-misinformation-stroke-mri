import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def resample_triplet(dwi, adc, mask, spacing=(2.,2.,6.)):
    images=[nib.as_closest_canonical(im) for im in (dwi,adc,mask)]
    first=images[0]
    if len(first.shape)!=3: raise ValueError('DWI must be three-dimensional')
    for im in images:
        if len(im.shape)!=3 or im.shape!=first.shape or not np.allclose(im.affine,first.affine,atol=1e-3,rtol=0):
            raise ValueError('DWI, ADC and mask grid mismatch')
        if not np.isfinite(np.asarray(im.dataobj)).all(): raise ValueError('nonfinite image data')
    old=nib.affines.voxel_sizes(first.affine)
    target=np.asarray(spacing,float)
    if np.any(old<=0) or np.any(target<=0): raise ValueError('invalid spacing')
    scale=target/old
    affine=first.affine@np.diag([*scale,1.])
    shape=tuple(np.maximum(1,np.ceil((np.asarray(first.shape)-1)/scale).astype(int)+1))
    grid=(shape,affine)
    return tuple(resample_from_to(im,grid,order=order,mode='constant',cval=0.) for im,order in zip(images,(1,1,0)))


def clean_adc_background(adc, target_grid, brain, lesion):
    from scipy.ndimage import binary_dilation
    raw=np.asarray(adc.dataobj,dtype=np.float32)
    bad=~np.isfinite(raw); count=int(bad.sum())
    overlap=0
    if count:
        expanded=nib.Nifti1Image(binary_dilation(bad,structure=np.ones((3,3,3),dtype=bool),iterations=1).astype(np.uint8),adc.affine)
        target_bad=np.asarray(resample_from_to(expanded,target_grid,order=0).dataobj)>0
        overlap=int((target_bad & (np.asarray(brain,dtype=bool)|np.asarray(lesion,dtype=bool))).sum())
        if overlap: raise ValueError(f'ADC nonfinite region touches brain or lesion ({overlap} target voxels; {count} source)')
    return nib.Nifti1Image(np.where(bad,0,raw),adc.affine,adc.header),count,overlap


def external_integrity_ok(ig):
    if not ig['world_side_ok']: return False,'world_side'
    if set(ig['levels'])!={'FULL','PARTIAL'}: return False,'missing_level'
    for level,li in ig['levels'].items():
        if li['occlusion_px_ow']!=0: return False,f'occlusion_{level}'
        if not li['ow_opposite_ok'] or li['oc_side_ok'] is not True or li.get('lesion_side_ok') is not True: return False,f'side_{level}'
        if level=='FULL' and not (li.get('tile_ratio') and li['tile_ratio']>=1.2): return False,'tile_ratio_full'
    return True,'ok'
