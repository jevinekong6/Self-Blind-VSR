
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _extract_frames(arr):
    if arr.ndim == 2:
        return [arr]

    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            return [arr]
        return [arr[i] for i in range(arr.shape[0])]

    if arr.ndim == 4:
        if arr.shape[0] == 1:
            return [arr[0, i] for i in range(arr.shape[1])]
        if arr.shape[1] == 1:
            return [arr[i, 0] for i in range(arr.shape[0])]
        if arr.shape[0] > 1 and arr.shape[1] > 1 and arr.shape[-1] in (1, 3, 4):
            return [arr[i] for i in range(arr.shape[0])]
        if arr.shape[0] > 1 and arr.shape[1] > 1:
            frames = []
            for batch_idx in range(arr.shape[0]):
                for frame_idx in range(arr.shape[1]):
                    frames.append(arr[batch_idx, frame_idx])
            return frames

    raise ValueError(f"Unsupported array shape {arr.shape}; expected 2D, 3D, or 4D data")


def _to_rgb(frame):
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = frame[..., None]
    if frame.ndim == 3 and frame.shape[2] == 1:
        frame = np.repeat(frame, 3, axis=2)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[..., :3]
    elif frame.ndim == 3 and frame.shape[2] == 3:
        pass
    else:
        raise ValueError(f"Unsupported image shape {frame.shape}; expected HxW, HxWx1, HxWx3, or HxWx4")

    frame = frame.astype(np.float32)
    if frame.ndim == 3 and frame.shape[2] == 3:
        frame = np.moveaxis(frame, -1, 0) if frame.shape[0] == 3 and frame.shape[2] == 3 else frame

    if np.issubdtype(frame.dtype, np.integer):
        frame = frame.astype(np.float32)

    if frame.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    low = np.percentile(frame, 1)
    high = np.percentile(frame, 99)
    if high <= low:
        frame = np.clip(frame, 0.0, 1.0)
    else:
        frame = np.clip((frame - low) / (high - low), 0.0, 1.0)

    return (frame * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_path", required=True, help="Path to the .npy file containing LR data")
    parser.add_argument("--sr_path", required=False, default=None, help="Optional path to the SR.npy file")
    parser.add_argument("--output_dir", required=False, default=None, help="Optional output directory")
    parser.add_argument("--flat_output", action="store_true", help="Write all frames directly into the output directory")

    args = parser.parse_args()

    LR_path = os.path.abspath(args.lr_path)
    SR_path = os.path.abspath(args.sr_path) if args.sr_path else None

    if not os.path.exists(LR_path):
        raise FileNotFoundError(f"LR .npy file not found: {LR_path}")

    if args.output_dir:
        png_result_dir = Path(args.output_dir)
    elif SR_path is not None:
        sr_parent_dir = Path(SR_path).parent
        sr_name = Path(SR_path).stem
        png_result_dir = sr_parent_dir / f"{sr_name}_LR_SR_images"
    else:
        png_result_dir = Path(LR_path).resolve().parent / f"{Path(LR_path).stem}_images"

    png_result_dir.mkdir(exist_ok=True, parents=True)

    testLR = np.load(LR_path, allow_pickle=False)
    lr_mean = float(np.mean(testLR))
    frames = _extract_frames(testLR)

    print(f"Loaded {LR_path} with shape {testLR.shape}")
    print(f"Saving {len(frames)} PNG file(s) to {png_result_dir}")

    for i, frame in enumerate(frames, 1):
        output_name = f"frame_{i:03d}.png"
        output_path = png_result_dir / output_name
        rgb_frame = _to_rgb(frame)
        rgb_frame = np.clip(rgb_frame, 0, 255).astype(np.uint8)
        Image.fromarray(rgb_frame).save(output_path)

    if SR_path is not None:
        if not os.path.exists(SR_path):
            raise FileNotFoundError(f"SR .npy file not found: {SR_path}")

        sr = np.load(SR_path, allow_pickle=False)
        sr_mean = float(np.mean(sr))
        brightness_ratio = lr_mean / (sr_mean + 1e-8)
        sr_scaled = np.clip(sr * brightness_ratio, 0, 3400)

        output_name = "SR_scaled.png"
        output_path = png_result_dir / output_name
        rgb_sr = _to_rgb(sr_scaled)
        rgb_sr = np.clip(rgb_sr, 0, 255).astype(np.uint8)
        Image.fromarray(rgb_sr).save(output_path)

    print(f"Extracted PNG images to {png_result_dir}")


if __name__ == "__main__":
    main()