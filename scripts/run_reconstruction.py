"""Run VQGAN reconstruction on ImageNet validation images and compute metrics.

Metrics computed:
  - PSNR (Peak Signal-to-Noise Ratio)
  - SSIM (Structural Similarity Index)
  - LPIPS (Learned Perceptual Image Patch Similarity)
  - R-FID (Reconstruction FID via torch-fidelity)
  - MSE (Mean Squared Error in [-1,1] space)
"""
import argparse
import os
import sys

import albumentations
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from taming.models.vqgan import VQModel
from taming.modules.losses.lpips import LPIPS


def load_config(config_path):
    return OmegaConf.load(config_path)


def load_vqgan(config, ckpt_path):
    model = VQModel(**config.model.params)
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(sd, strict=False)
    return model.eval()


def preprocess_pil(pil_image, size=256):
    """Preprocess a PIL image to [-1, 1] numpy array."""
    if not pil_image.mode == "RGB":
        pil_image = pil_image.convert("RGB")
    image = np.array(pil_image).astype(np.uint8)
    transform = albumentations.Compose([
        albumentations.SmallestMaxSize(max_size=size),
        albumentations.CenterCrop(height=size, width=size),
    ])
    image = transform(image=image)["image"]
    image = (image / 127.5 - 1.0).astype(np.float32)
    return image


def tensor_to_pil(x):
    """Convert a [-1, 1] tensor (C, H, W) to PIL Image."""
    x = torch.clamp(x, -1.0, 1.0)
    x = (x + 1.0) / 2.0
    x = x.permute(1, 2, 0).cpu().numpy()
    x = (255 * x).astype(np.uint8)
    return Image.fromarray(x)


def compute_mse_psnr(img1, img2):
    """Compute MSE and PSNR between two [-1,1] tensors."""
    mse = torch.mean((img1 - img2) ** 2).item()
    if mse == 0:
        return mse, float("inf")
    psnr = 10 * np.log10(4.0 / mse)
    return mse, psnr


def compute_ssim_batch(originals, reconstructions):
    """Compute SSIM for a batch of [-1,1] tensors. Returns list of per-image SSIM."""
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    orig_01 = (originals + 1.0) / 2.0
    rec_01 = (reconstructions + 1.0) / 2.0
    scores = []
    for i in range(orig_01.shape[0]):
        s = ssim_fn(rec_01[i:i+1], orig_01[i:i+1], data_range=1.0)
        scores.append(s.item())
    return scores


def main():
    parser = argparse.ArgumentParser(description="Run VQGAN reconstruction on ImageNet validation images")
    parser.add_argument("--num_samples", type=int, default=50000, help="Number of images to reconstruct")
    parser.add_argument("--outdir", type=str, default="outputs/reconstructions", help="Output directory")
    parser.add_argument("--data_dir", type=str, default="data/imagenet_raw/data",
                        help="Path to directory with parquet files")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
    parser.add_argument("--image_size", type=int, default=256, help="Image resolution")
    parser.add_argument("--save_images", action="store_true",
                        help="Save side-by-side comparison images (slow for full val set)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset lazily via pyarrow for memory efficiency
    print("Loading ImageNet validation set...")
    import pyarrow.parquet as pq
    parquet_files = sorted(
        [os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.endswith(".parquet")]
    )
    if not parquet_files:
        raise RuntimeError(f"No parquet files found in {args.data_dir}")
    print(f"Found {len(parquet_files)} parquet files")

    # Build index of (file_idx, row_within_file) for lazy access
    file_row_counts = []
    for pf in parquet_files:
        meta = pq.read_metadata(pf)
        file_row_counts.append(meta.num_rows)
    total_rows = sum(file_row_counts)
    num_samples = min(args.num_samples, total_rows)
    print(f"Using {num_samples} / {total_rows} images")

    # Build cumulative index for mapping global idx -> (file_idx, local_idx)
    cum_counts = np.cumsum(file_row_counts)

    def get_image(global_idx):
        """Lazily load a single image from parquet by index."""
        file_idx = np.searchsorted(cum_counts, global_idx, side="right")
        local_idx = global_idx - (cum_counts[file_idx - 1] if file_idx > 0 else 0)
        table = pq.read_table(parquet_files[file_idx], columns=["image"])
        img_data = table.column("image")[local_idx].as_py()
        # img_data is a dict with 'bytes' and 'path'
        import io
        pil_img = Image.open(io.BytesIO(img_data["bytes"]))
        return pil_img

    # For efficiency, read one file at a time and process all its rows
    def iterate_batches(batch_size, num_samples):
        """Yield batches of preprocessed images by reading parquet files sequentially."""
        global_idx = 0
        for file_idx, pf in enumerate(parquet_files):
            if global_idx >= num_samples:
                break
            table = pq.read_table(pf, columns=["image"])
            n_rows = table.num_rows
            for local_start in range(0, n_rows, batch_size):
                if global_idx >= num_samples:
                    break
                local_end = min(local_start + batch_size, n_rows, num_samples - global_idx + local_start)
                batch_np = []
                import io
                for i in range(local_start, local_end):
                    img_data = table.column("image")[i].as_py()
                    pil_img = Image.open(io.BytesIO(img_data["bytes"]))
                    batch_np.append(preprocess_pil(pil_img, size=args.image_size))
                yield global_idx, batch_np
                global_idx += len(batch_np)
            del table  # free memory

    # Load LPIPS model
    print("Loading LPIPS model...")
    lpips_model = LPIPS().eval().to(device)

    # Model configs
    models_info = {
        "vqgan_f16_1024": {
            "config": "logs/vqgan_imagenet_f16_1024/configs/model.yaml",
            "ckpt": "logs/vqgan_imagenet_f16_1024/checkpoints/last.ckpt",
        },
        "vqgan_f16_16384": {
            "config": "logs/vqgan_imagenet_f16_16384/configs/model.yaml",
            "ckpt": "logs/vqgan_imagenet_f16_16384/checkpoints/last.ckpt",
        },
    }

    all_results = {}

    for model_name, info in models_info.items():
        print(f"\n{'='*60}")
        print(f"Loading {model_name}...")
        config = load_config(info["config"])
        model = load_vqgan(config, info["ckpt"]).to(device)

        # Directories for saving images (needed for FID)
        orig_dir = os.path.join(args.outdir, model_name, "originals")
        rec_dir = os.path.join(args.outdir, model_name, "reconstructions")
        os.makedirs(orig_dir, exist_ok=True)
        os.makedirs(rec_dir, exist_ok=True)
        if args.save_images:
            compare_dir = os.path.join(args.outdir, model_name, "comparisons")
            os.makedirs(compare_dir, exist_ok=True)

        mse_values = []
        psnr_values = []
        ssim_values = []
        lpips_values = []

        n_batches = (num_samples + args.batch_size - 1) // args.batch_size
        pbar = tqdm(iterate_batches(args.batch_size, num_samples),
                    total=n_batches, desc=f"Reconstructing ({model_name})")

        for start_idx, batch_np in pbar:
            # (B, H, W, C) -> (B, C, H, W)
            batch_tensor = torch.tensor(np.stack(batch_np)).permute(0, 3, 1, 2).to(device)

            with torch.no_grad():
                quant, _, _ = model.encode(batch_tensor)
                reconstructed = model.decode(quant)

                # LPIPS (expects [-1, 1])
                lpips_batch = lpips_model(batch_tensor, reconstructed)
                lpips_values.extend(lpips_batch.squeeze().cpu().tolist() if lpips_batch.numel() > 1
                                    else [lpips_batch.item()])

            # MSE and PSNR per image
            for j in range(batch_tensor.shape[0]):
                mse, psnr = compute_mse_psnr(batch_tensor[j], reconstructed[j])
                mse_values.append(mse)
                psnr_values.append(psnr)

            # SSIM per image
            ssim_values.extend(compute_ssim_batch(batch_tensor, reconstructed))

            # Save images for FID computation
            for j in range(batch_tensor.shape[0]):
                img_idx = start_idx + j
                orig_pil = tensor_to_pil(batch_tensor[j])
                rec_pil = tensor_to_pil(reconstructed[j])
                orig_pil.save(os.path.join(orig_dir, f"{img_idx:05d}.png"))
                rec_pil.save(os.path.join(rec_dir, f"{img_idx:05d}.png"))

                if args.save_images:
                    combined = Image.new("RGB", (args.image_size * 2, args.image_size))
                    combined.paste(orig_pil, (0, 0))
                    combined.paste(rec_pil, (args.image_size, 0))
                    combined.save(os.path.join(compare_dir, f"{img_idx:05d}.png"))

        # Per-image metrics summary
        mean_mse = np.mean(mse_values)
        std_mse = np.std(mse_values)
        mean_psnr = np.mean(psnr_values)
        std_psnr = np.std(psnr_values)
        mean_ssim = np.mean(ssim_values)
        std_ssim = np.std(ssim_values)
        mean_lpips = np.mean(lpips_values)
        std_lpips = np.std(lpips_values)

        print(f"\n{model_name} per-image metrics ({num_samples} images):")
        print(f"  MSE:   {mean_mse:.4f} +/- {std_mse:.4f}")
        print(f"  PSNR:  {mean_psnr:.1f} +/- {std_psnr:.1f} dB")
        print(f"  SSIM:  {mean_ssim:.2f} +/- {std_ssim:.2f}")
        print(f"  LPIPS: {mean_lpips:.2f} +/- {std_lpips:.2f}")

        # Compute R-FID using torch-fidelity
        print(f"\nComputing R-FID for {model_name}...")
        from torch_fidelity import calculate_metrics
        fid_metrics = calculate_metrics(
            input1=rec_dir,
            input2=orig_dir,
            cuda=(device.type == "cuda"),
            fid=True,
            isc=False,
            kid=False,
        )
        rfid = fid_metrics["frechet_inception_distance"]
        print(f"  R-FID: {rfid:.2f}")

        all_results[model_name] = {
            "mse": f"{mean_mse:.4f} +/- {std_mse:.4f}",
            "psnr": f"{mean_psnr:.1f} +/- {std_psnr:.1f}",
            "ssim": f"{mean_ssim:.2f} +/- {std_ssim:.2f}",
            "lpips": f"{mean_lpips:.2f} +/- {std_lpips:.2f}",
            "rfid": f"{rfid:.2f}",
        }

        # Free GPU memory before loading next model
        del model
        torch.cuda.empty_cache()

    # Final summary
    print(f"\n{'='*60}")
    print(f"Final Summary ({num_samples} images)")
    print(f"{'='*60}")
    header = f"{'Metric':<10} {'vqgan_f16_1024':<25} {'vqgan_f16_16384':<25} {'Paper (1024)':<20} {'Paper (16384)':<20}"
    print(header)
    print("-" * len(header))

    paper = {
        "vqgan_f16_1024":  {"mse": "N/A", "psnr": "19.4 +/- 3.3", "ssim": "0.50 +/- 0.18", "lpips": "1.98 +/- 0.43", "rfid": "7.94"},
        "vqgan_f16_16384": {"mse": "N/A", "psnr": "19.9 +/- 3.4", "ssim": "0.51 +/- 0.18", "lpips": "1.83 +/- 0.42", "rfid": "4.98"},
    }

    for metric in ["mse", "psnr", "ssim", "lpips", "rfid"]:
        name = {"mse": "MSE", "psnr": "PSNR", "ssim": "SSIM", "lpips": "LPIPS", "rfid": "R-FID"}[metric]
        v1 = all_results.get("vqgan_f16_1024", {}).get(metric, "N/A")
        v2 = all_results.get("vqgan_f16_16384", {}).get(metric, "N/A")
        p1 = paper["vqgan_f16_1024"][metric]
        p2 = paper["vqgan_f16_16384"][metric]
        print(f"{name:<10} {v1:<25} {v2:<25} {p1:<20} {p2:<20}")

    print(f"\nImages saved to: {args.outdir}")


if __name__ == "__main__":
    main()
