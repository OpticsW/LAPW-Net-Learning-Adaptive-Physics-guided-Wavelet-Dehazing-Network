import torch
from torch.utils.data import DataLoader
import os
import numpy as np
from torchvision.transforms import v2
from SSIM_method import SSIM
from PIL import Image
import warnings
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning)


# -------------------------- Import modules & config consistent with training script --------------------------
from model import Net
from My_Dataset import DehazeDataset

# ========================== Modifiable Config Section ==========================
# Model name for output directory naming
MODEL_NAME = "Net"

# Hyperparameter configuration consistent with training pipeline
HYPERPARAMS = {
    "DATA": {
        "DATA_ROOT": "",
        "IMAGE_SIZE": (512, 512),
        "USE_RANDOM_CROP": True,
        "CROP_SIZE": (512, 512),
        "PADDING_SIZE": 0,
        "SPLITS": {"train": "train", "val": "val", "test": "test"},
        "PRELOAD_TO_MEMORY": False,
        "CACHE_SIZE": {"train": 128, "val": 64, "test": 64},
        "USE_NORMALIZE": False,
        "CHECK_NAN_IN_DATA": True,
    },
    "MODEL": {
        "IN_CHANNELS": 3,
        "OUT_CHANNELS": 3,
    },
    "TRAIN": {
        "BATCH_SIZE": 1,
    }
}

# Weight & output path settings
weight_root = r""
model_weight_name = "net_model_best.pth"
save_dir_base = ""
# ========================== End of Config Section ==========================

# -------------------------- Extract hyperparameters to avoid hardcoding --------------------------
# Data config
DATA_ROOT = HYPERPARAMS["DATA"]["DATA_ROOT"]
PADDING_SIZE = HYPERPARAMS["DATA"]["PADDING_SIZE"]
CROP_SIZE = HYPERPARAMS["DATA"]["CROP_SIZE"]
USE_NORMALIZE = HYPERPARAMS["DATA"]["USE_NORMALIZE"]
CACHE_SIZE_TEST = HYPERPARAMS["DATA"]["CACHE_SIZE"]["test"]
DATASET_TYPE = HYPERPARAMS["DATA"]["SPLITS"]["test"]
IMAGE_SIZE = HYPERPARAMS["DATA"]["IMAGE_SIZE"]

# Model config
IN_CHANNELS = HYPERPARAMS["MODEL"]["IN_CHANNELS"]
OUT_CHANNELS = HYPERPARAMS["MODEL"]["OUT_CHANNELS"]


# -------------------------- Global Basic Settings --------------------------
# Compute device initialization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Computation device: {device}")

# Create temporary output directory
temp_save_dir = os.path.join(save_dir_base, f"{MODEL_NAME}_temp")
os.makedirs(temp_save_dir, exist_ok=True)
print(f"Temporary output directory: {temp_save_dir}")

# -------------------------- Data transform (consistent with validation/test transform in training code) --------------------------
val_test_transform = v2.Compose([
    v2.Resize(IMAGE_SIZE, interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) if USE_NORMALIZE else v2.Lambda(lambda x: x),
])

# -------------------------- Denormalization function reused from training pipeline --------------------------
def denormalize(tensor):
    if not USE_NORMALIZE:
        return tensor.clamp(0.0, 1.0)
    return (tensor / 2 + 0.5).clamp(0.0, 1.0)

# -------------------------- Load test dataset with unified config --------------------------
print("Loading test dataset...")
test_dataset = DehazeDataset(
    data_root=DATA_ROOT,
    dataset_type=DATASET_TYPE,
    transform=val_test_transform,
    preload_to_memory=HYPERPARAMS["DATA"]["PRELOAD_TO_MEMORY"],
    cache_size=CACHE_SIZE_TEST
)
test_dataloader = DataLoader(
    test_dataset,
    batch_size=HYPERPARAMS["TRAIN"]["BATCH_SIZE"],
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    pin_memory_device=str(device) if torch.cuda.is_available() else ""
)
print(f"Total test samples: {len(test_dataset)}")
sample_haze, sample_clear = test_dataset[0]
print(f"Tensor value range from dataset: haze={sample_haze.min():.2f} ~ {sample_haze.max():.2f}")

# -------------------------- Model initialization --------------------------
model = Net(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS).to(device, dtype=torch.float32)
model_path = os.path.join(weight_root, model_weight_name)

# Load model checkpoint
if os.path.exists(model_path):
    try:
        # Load full checkpoint containing optimizer state (standard training save format)
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Successfully loaded full checkpoint from {model_path}")
    except Exception:
        # Fallback for weight-only file
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Successfully loaded weight-only state dict from {model_path}")
else:
    print(f"Model checkpoint file not found at {model_path}")
    exit()

# -------------------------- Metric calculator initialization --------------------------
ssim_calculator = SSIM(window_size=11, size_average=True).to(device)
total_psnr = 0.0
total_ssim = 0.0
num_samples = len(test_dataset)

# -------------------------- Inference pipeline: generate images & calculate metrics --------------------------
print("\nStarting inference & image saving process...")
model.eval()
with torch.no_grad():
    for batch_idx, (hazy_img, clear_img) in enumerate(test_dataloader):
        # Transfer tensor to target device
        hazy_img = hazy_img.to(device)
        clear_img = clear_img.to(device)

        # Model inference, take first 3 channels as RGB output
        output = model(hazy_img)[:, :3, :, :]

        # Recover value range to [0,1] for metric calculation and image export
        output_denorm = denormalize(output)
        clear_img_denorm = denormalize(clear_img)

        # Batch-wise PSNR calculation & accumulation
        mse = torch.mean((output_denorm - clear_img_denorm) ** 2, dim=[1, 2, 3])
        psnr = 10 * torch.log10(1 / (mse + 1e-8))
        total_psnr += psnr.sum().item()

        # Batch-wise SSIM calculation & accumulation
        ssim = ssim_calculator(output_denorm, clear_img_denorm)
        total_ssim += ssim.item() * hazy_img.shape[0]

        # Save each single sample in current batch
        for idx_in_batch in range(hazy_img.shape[0]):
            global_idx = batch_idx * hazy_img.shape[0] + idx_in_batch
            if global_idx >= num_samples:
                break

            # Convert normalized tensor to uint8 PIL image
            single_output = output_denorm[idx_in_batch].permute(1, 2, 0).cpu().numpy()
            single_output = (single_output * 255).astype(np.uint8)
            single_output_img = Image.fromarray(single_output)

            save_path = os.path.join(temp_save_dir, f"{global_idx:04d}.png")
            single_output_img.save(save_path)

        # Print progress every 10 batches or at final batch
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(test_dataloader):
            print(
                f"Progress: {batch_idx+1}/{len(test_dataloader)} | "
                f"Batch avg PSNR: {psnr.mean().item():.2f} dB | "
                f"Batch SSIM: {ssim.item():.4f}"
            )

# -------------------------- Compute overall average metrics --------------------------
avg_psnr = total_psnr / num_samples
avg_ssim = total_ssim / num_samples

print("\n" + "="*60)
print(f"Average PSNR over test set: {avg_psnr:.4f} dB")
print(f"Average SSIM over test set: {avg_ssim:.4f}")
print("="*60)

# -------------------------- Rename output directory with quantitative metrics --------------------------
final_save_dir = os.path.join(save_dir_base, f"{MODEL_NAME}_{avg_ssim:.4f}_{avg_psnr:.2f}dB")

# Remove old folder if exists
if os.path.exists(final_save_dir):
    import shutil
    shutil.rmtree(final_save_dir)
    print(f"Removed existing old directory: {final_save_dir}")

# Rename temporary folder to final named directory
os.rename(temp_save_dir, final_save_dir)
print(f"\nAll recovered images saved to: {final_save_dir}")
print(f"Total processed test samples: {num_samples}")