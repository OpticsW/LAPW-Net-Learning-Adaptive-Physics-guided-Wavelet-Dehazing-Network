import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
from PIL import Image
import torchvision.transforms.v2 as transforms


class DehazeDataset(Dataset):
    def __init__(self,
                 data_root,
                 dataset_type='train',
                 transform=None,
                 preload_to_memory=False,
                 cache_size=32):
        """
        Haze removal dataset class supporting train set sampling
        Args:
            data_root: root directory of dataset
            dataset_type: dataset partition, options: train / val / test
            transform: image augmentation transform pipeline
            preload_to_memory: whether to load all samples into RAM at initialization
            cache_size: maximum number of recently accessed samples cached dynamically
        """
        self.dataset_type = dataset_type
        self.transform = transform
        self.preload_to_memory = preload_to_memory
        self.cache_size = cache_size
        self._cache = {}  # cache storage: {index: (haze_tensor, gt_tensor)}
        self.data_root = data_root

        # Assign subfolders for hazy images and ground truth
        self.haze_dir = os.path.join(data_root, dataset_type, 'hazy')
        self.gt_dir = os.path.join(data_root, dataset_type, 'GT')

        # Check dataset folder & file integrity
        self._validate_dataset_integrity()

        # Collect sorted image paths to guarantee one-to-one matching
        img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
        self.haze_paths = self._get_image_paths(self.haze_dir, img_extensions)
        self.gt_paths = self._get_image_paths(self.gt_dir, img_extensions)

        # Full dataset preloading for small datasets
        if self.preload_to_memory:
            self._preload_data()
        else:
            self._cache = {}

        self.total_samples = len(self.haze_paths)
        # Print dataset initialization log
        if self.dataset_type == 'train':
            print(
                f"{dataset_type} dataset loaded completely: {self.total_samples} samples | dynamic cache limit: {cache_size} | root path: {data_root}")
        else:
            print(
                f"{dataset_type} dataset loaded: {self.total_samples} samples | dynamic cache limit: {cache_size} | root path: {data_root}")

    def _validate_dataset_integrity(self):
        """Check existence and validity of dataset folders and matched image pairs"""
        # Verify target folders exist
        for dir_path in [self.haze_dir, self.gt_dir]:
            if not os.path.isdir(dir_path):
                raise NotADirectoryError(
                    f"Dataset folder missing: {dir_path}\n"
                    f"Double check root path '{self.data_root}' and partition '{self.dataset_type}'"
                )

        # Verify folders are not empty
        haze_files = glob.glob(os.path.join(self.haze_dir, '*'))
        gt_files = glob.glob(os.path.join(self.gt_dir, '*'))
        if len(haze_files) == 0:
            raise FileNotFoundError(f"Hazy image folder is empty: {self.haze_dir}")
        if len(gt_files) == 0:
            raise FileNotFoundError(f"Ground truth folder is empty: {self.gt_dir}")

        # Check matching quantity of hazy and ground truth images
        if len(haze_files) != len(gt_files):
            raise ValueError(
                f"Mismatched sample count between hazy and ground truth!\n"
                f"Hazy images: {len(haze_files)} | GT images: {len(gt_files)}"
            )

    def _get_image_paths(self, dir_path, extensions):
        """Return sorted list of image paths with supported file extensions"""
        paths = sorted([
            p for p in glob.glob(os.path.join(dir_path, '*'))
            if p.lower().endswith(extensions)
        ])
        if not paths:
            raise FileNotFoundError(
                f"No supported image files found under {dir_path}\n"
                f"Supported formats: {extensions}"
            )
        return paths

    def _preload_data(self):
        """Load all samples into RAM, recommended only for tiny datasets"""
        print(f"Preloading {self.dataset_type} dataset into memory ({self.total_samples} samples)...")
        self._cache = {}
        for idx in range(self.total_samples):
            haze_tensor, gt_tensor = self._load_and_process(idx)
            self._cache[idx] = (haze_tensor, gt_tensor)
        # Rough memory estimation: 512×512×3 float32 ≈ 3 MB per image
        approx_memory = self.total_samples * 3 / 1024
        print(f"Preload finished, estimated memory footprint: {approx_memory:.2f} MB")

    def _load_and_process(self, idx):
        """Load single image pair, convert to normalized tensor without augmentation transforms"""
        haze_path = self.haze_paths[idx]
        gt_path = self.gt_paths[idx]

        # Match filenames to ensure paired samples
        haze_name = os.path.splitext(os.path.basename(haze_path))[0]
        gt_name = os.path.splitext(os.path.basename(gt_path))[0]
        if haze_name != gt_name:
            raise ValueError(
                f"Unmatched sample filenames!\n"
                f"Hazy image: {haze_name} ({haze_path})\n"
                f"GT image: {gt_name} ({gt_path})"
            )

        # Read images and force RGB mode to avoid single-channel grayscale issues
        try:
            with Image.open(haze_path) as img:
                haze_img = img.convert('RGB')
            with Image.open(gt_path) as img:
                gt_img = img.convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Failed to read image file: {haze_path} or {gt_path}\nError: {str(e)}") from e

        # Match resolution of hazy and ground truth images
        if haze_img.size != gt_img.size:
            raise ValueError(
                f"Resolution mismatch between paired samples!\n"
                f"Hazy {haze_name}: {haze_img.size} | GT {gt_name}: {gt_img.size}"
            )

        # Normalize pixel range [0, 255] → [0, 1]
        haze_np = np.array(haze_img, dtype=np.float32) / 255.0
        gt_np = np.array(gt_img, dtype=np.float32) / 255.0

        # Sanity check for valid pixel values
        if not (np.all(haze_np >= -1e-5) and np.all(haze_np <= 1 + 1e-5)):
            raise ValueError(f"Invalid pixel values detected in hazy image {haze_name}, expected range [0, 255]")
        if not (np.all(gt_np >= -1e-5) and np.all(gt_np <= 1 + 1e-5)):
            raise ValueError(f"Invalid pixel values detected in GT image {gt_name}, expected range [0, 255]")

        # Rearrange dimension: (H, W, C) → (C, H, W) tensor
        haze_tensor = torch.from_numpy(haze_np.transpose(2, 0, 1))
        gt_tensor = torch.from_numpy(gt_np.transpose(2, 0, 1))

        return haze_tensor, gt_tensor

    def __len__(self):
        """Return total number of samples in dataset partition"""
        return self.total_samples

    def __getitem__(self, idx):
        """Fetch paired hazy & GT sample with dynamic cache and synchronized augmentation"""
        # Handle negative index for Subset compatibility
        if idx < 0:
            idx = self.total_samples + idx
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(f"Sample index {idx} out of valid range (total samples: {self.total_samples})")

        # Return cached tensor pair if available
        if idx in self._cache:
            return self._cache[idx]

        haze_tensor, gt_tensor = self._load_and_process(idx)

        # Apply identical random augmentation to hazy and ground truth images
        if self.transform is not None:
            if isinstance(self.transform, transforms.Compose):
                # Preserve random state to sync random operations (random crop, flip etc.)
                rng_state = torch.get_rng_state()
                haze_tensor = self.transform(haze_tensor)
                torch.set_rng_state(rng_state)
                gt_tensor = self.transform(gt_tensor)
            else:
                haze_tensor = self.transform(haze_tensor)
                gt_tensor = self.transform(gt_tensor)

        # Dynamic LRU-like cache eviction when preload mode is disabled
        if not self.preload_to_memory:
            if len(self._cache) >= self.cache_size:
                oldest_idx = next(iter(self._cache.keys()))
                del self._cache[oldest_idx]
            self._cache[idx] = (haze_tensor, gt_tensor)

        return haze_tensor, gt_tensor