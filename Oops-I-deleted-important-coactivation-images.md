```python
import nibabel as nib
import numpy as np
from neurosynth import meta
from neurosynth.base.dataset import Dataset
from nsweb.initializers import settings
import re
from os.path import join, exists
from joblib import Parallel, delayed
import os


def get_nonzero_coords():
    """
    Get world coordinates (x,y,z) of all non-zero voxels in anatomical.nii.gz.

    Returns
    -------
    numpy.ndarray
        Array of shape (N, 3) containing x,y,z coordinates of non-zero voxels
    """
    # Load the anatomical image
    nifti_path = join(settings.IMAGE_DIR, 'anatomical.nii.gz')
    img = nib.load(nifti_path)
    data = img.get_fdata()

    # Find non-zero voxel indices
    nonzero_ijk = np.argwhere(data != 0)

    # Convert from voxel indices to world coordinates using affine
    affine = img.affine
    xyz_coords = nib.affines.apply_affine(affine, nonzero_ijk)

    # Round coordinates to integers
    xyz_coords = np.round(xyz_coords).astype(int)

    return xyz_coords


def extract_coords_from_filename(filename):
    """
    Extract coordinates from a filename.

    Parses x,y,z coordinates from filenames that follow the pattern 
    with _6 suffix.

    Parameters
    ----------
    filename : str
        Filename to parse for coordinates

    Returns
    -------
    tuple or None
        (x, y, z) coordinates if found, None otherwise
    """
    match = re.search(r'(\d+)_(-?\d+)_(-?\d+)_6', filename)
    if match:
        x, y, z = map(int, match.groups())
        return (x, y, z)
    return None


def create_coactivation_map(dataset, x, y, z, outdir, r=6, min_studies=0.01):
    """
    Generate a coactivation map for the given seed voxel.

    Parameters
    ----------
    dataset : neurosynth.base.dataset.Dataset
        The neurosynth dataset to use for analysis
    x, y, z : int
        Coordinates of the seed voxel
    outdir : str
        Directory to save output files
    r : int, optional
        Radius in mm for study selection (default: 6)
    min_studies : float, optional
        Minimum proportion of studies (default: 0.01)

    Returns
    -------
    bool
        True if successful, False otherwise
    """
    try:
        # Ensure coordinates are integers
        x, y, z = int(round(x)), int(round(y)), int(round(z))
        
        # Check if output file already exists
        prefix = f'metaanalytic_coactivation_{x}_{y}_{z}'
        output_file = join(
            outdir,
            f'{prefix}_association-test_z_FDR_0.01.nii.gz'
        )

        if exists(output_file):
            print(f"Skipping existing map for coordinates {x}, {y}, {z}")
            return True

        # Get studies that report activation within r mm of the seed
        ids = dataset.get_studies(peaks=[[x, y, z]], r=r)

        # Only proceed if we have enough studies
        if len(ids) < 50:
            print(
                f"Too few studies ({len(ids)}) for coordinates {x}, {y}, {z}"
            )
            return False

        # Run meta-analysis
        ma = meta.MetaAnalysis(dataset, ids, min_studies=min_studies)
        ma.save_results(
            outdir,
            prefix,
            image_list=['association-test_z_FDR_0.01']
        )
        print(f"Successfully generated map for coordinates {x}, {y}, {z}")
        return True

    except Exception as e:
        print(f"Error generating map for coordinates {x}, {y}, {z}: {str(e)}")
        return False


def generate_coactivation_maps(coords, n_jobs=-1, r=6, min_studies=0.01):
    """
    Generate coactivation maps for multiple coordinates in parallel.

    Parameters
    ----------
    coords : list of tuples
        List of (x, y, z) coordinates to generate maps for
    n_jobs : int, optional
        Number of parallel jobs. -1 means using all processors (default: -1)
    r : int, optional
        Radius in mm for study selection (default: 6)
    min_studies : float, optional
        Minimum proportion of studies (default: 0.01)

    Returns
    -------
    list
        List of boolean results indicating success/failure for each coordinate
    """
    # Load dataset once to be shared across processes
    dataset = Dataset.load(settings.PICKLE_DATABASE)

    # Ensure output directory exists
    outdir = join(settings.IMAGE_DIR, 'coactivation')
    os.makedirs(outdir, exist_ok=True)

    # Use joblib for parallel processing
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(create_coactivation_map)(
            dataset, x, y, z, outdir, r, min_studies
        ) for x, y, z in coords
    )

    # Report summary
    successful = sum(1 for r in results if r)
    print("\nCompleted coactivation map generation:")
    print(f"Successfully generated {successful} out of {len(coords)} maps")

    return results


if __name__ == '__main__':
    # Example usage:
    # Get coordinates from anatomical image
    coords = get_nonzero_coords()
    print(f"Found {len(coords)} non-zero coordinates")
    
    # Generate coactivation maps for these coordinates
    generate_coactivation_maps(coords)

```