import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def convert_image(input_path: Path, output_path: Path) -> None:
    img = Image.open(input_path).convert("L")
    rgb = np.stack([np.array(img, dtype=np.uint8)] * 3, axis=-1)
    Image.fromarray(rgb).save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Convert grayscale PNGs to 3-channel RGB PNGs")
    parser.add_argument("--input_dir", required=True, help="Folder containing grayscale PNG files")
    parser.add_argument("--output_dir", required=True, help="Folder to save RGB PNG files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(input_dir.glob("*.png"))
    if not png_files:
        print(f"No PNG files found in {input_dir}")
        return

    for img_path in png_files:
        out_path = output_dir / img_path.name
        convert_image(img_path, out_path)
        print(f"Converted {img_path.name} -> {out_path}")

    print(f"Finished converting {len(png_files)} files")


if __name__ == "__main__":
    main()
