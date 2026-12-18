"""Показать кадры с камеры гриппера и соответствующие действия из NPZ-эпизода."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", nargs="?", type=Path,
                        default=Path("dataset/demo/episode_0000.npz"))
    parser.add_argument("--steps", nargs="+", type=int, help="Индексы кадров с нуля")
    parser.add_argument("--output", type=Path, default=Path("episode_frames.png"))
    args = parser.parse_args()

    with np.load(args.episode, allow_pickle=False) as episode:
        images = episode["obs"]
        actions = episode["actions"]

    if images.ndim != 4 or images.shape[1:] != (84, 84, 3) or images.dtype != np.uint8:
        parser.error("obs должен содержать RGB-кадры uint8 формы (T, 84, 84, 3)")
    length = images.shape[0]
    if length == 0 or actions.shape != (length, 8):
        parser.error("эпизод должен иметь T > 0 и массив actions формы (T, 8)")

    print(f"obs.shape = {images.shape}, dtype = {images.dtype}")
    print(f"actions.shape = {actions.shape}, dtype = {actions.dtype}")

    steps = args.steps
    if steps is None:
        steps = np.linspace(0, length - 1, num=min(4, length), dtype=int).tolist()
    if any(step < 0 or step >= length for step in steps):
        parser.error(f"индексы кадров должны быть в диапазоне от 0 до {length - 1}")

    figure, axes = plt.subplots(1, len(steps), figsize=(3 * len(steps), 3.6),
                                squeeze=False, layout="constrained")
    for axis, step in zip(axes[0], steps, strict=True):
        action = actions[step]
        print(f"Шаг {step}: {np.array2string(action, precision=4)}")
        axis.imshow(images[step], interpolation="nearest")
        axis.set_title(f"Шаг {step}")
        axis.set_xticks([])
        axis.set_yticks([])
        first_row = "  ".join(f"{value:+.3f}" for value in action[:4])
        second_row = "  ".join(f"{value:+.3f}" for value in action[4:])
        axis.set_xlabel(f"{first_row}\n{second_row}", family="monospace", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    print(f"Кадры сохранены в {args.output}")


if __name__ == "__main__":
    main()
