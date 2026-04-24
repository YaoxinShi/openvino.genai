#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai
from openvino import Tensor
from PIL import Image


def mean_ms(metric) -> float:
    return float(metric.mean)


def first_token_infer_ms(perf_metrics) -> float:
    raw_metrics = perf_metrics.raw_metrics
    if not raw_metrics.token_infer_durations:
        raise RuntimeError("No first-token inference duration was recorded.")
    return float(raw_metrics.token_infer_durations[0]) / 1000.0


def load_image_tensor(image_path: Path) -> Tensor:
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image)
    return Tensor(image_array[None])


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze MiniCPM TTFT overhead.")
    parser.add_argument(
        "--model",
        default="/home/yaoxin/share/models/MiniCPM-V-4-ov-int4",
        help="Path to the exported OpenVINO MiniCPM model directory.",
    )
    parser.add_argument(
        "--image",
        default="/home/yaoxin/share/models/data/1_896x560/frame_1.jpg",
        help="Path to the input image.",
    )
    parser.add_argument(
        "--prompt",
        default="tell something about the picture",
        help="Prompt passed to the VLM.",
    )
    parser.add_argument("--device", default="GPU", help="Inference device.")
    parser.add_argument("--iters", type=int, default=6, help="Number of iterations.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum number of generated tokens.")
    parser.add_argument("--num-beams", type=int, default=2, help="Beam size.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    pipe = ov_genai.VLMPipeline(args.model, args.device)
    generation_config = ov_genai.GenerationConfig()
    generation_config.max_new_tokens = args.max_new_tokens
    generation_config.num_beams = args.num_beams
    generation_config.do_sample = False
    generation_config.ignore_eos = True

    image_tensor = load_image_tensor(Path(args.image))

    for iteration in range(args.iters):
        result = pipe.generate(args.prompt, image_tensor, generation_config)
        perf_metrics = result.perf_metrics

        ttft = mean_ms(perf_metrics.get_ttft())
        tokenization = mean_ms(perf_metrics.get_tokenization_duration())
        mm = mean_ms(perf_metrics.get_prepare_embeddings_duration())
        prefill = first_token_infer_ms(perf_metrics)
        overhead = ttft - tokenization - mm - prefill

        print(
            f"iter={iteration} "
            f"ttft={ttft:.2f} "
            f"tokenization={tokenization:.2f} "
            f"mm={mm:.2f} "
            f"prefill={prefill:.2f} "
            f"overhead={overhead:.2f}"
        )


if __name__ == "__main__":
    main()
