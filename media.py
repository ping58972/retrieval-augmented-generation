"""Render benchmark evidence from result dictionaries."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


INK = "#182640"
PAPER = "#f5f7fd"
BLUE = "#315bea"
TEAL = "#008780"
ROOT = Path(__file__).resolve().parent


def bar_chart(ax, values, *, xlabel="", maximum=None):
    names = list(values)
    positions = list(range(len(names)))
    ax.barh(positions, list(values.values()), color=[BLUE, TEAL] * len(names), height=0.56)
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    right = maximum if maximum is not None else max(values.values(), default=1) * 1.17
    ax.set_xlim(0, max(right * 1.1, 0.01))
    for position, value in zip(positions, values.values()):
        ax.text(value + right * 0.018, position, f"{value:.3g}", va="center", color=INK)


def save_chart(title, draw, directory, filename="results.png"):
    with plt.rc_context({
        "font.size": 12, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.facecolor": PAPER,
    }):
        fig, ax = plt.subplots(figsize=(10, 5.625), facecolor=PAPER, layout="constrained")
        ax.set_title(title, loc="left", fontweight="bold", pad=16)
        ax.grid(axis="x", alpha=0.19)
        ax.set_axisbelow(True)
        draw(ax)
        fig.savefig(directory / filename, dpi=128)
        plt.close(fig)


def workflow(title, steps, directory):
    fig = plt.figure(figsize=(10, 5.625), facecolor=INK)
    fig.text(0.06, 0.85, title, fontsize=24, color="white", weight="bold")
    slots = (0.06, 0.36, 0.66)
    for position, (label, detail) in zip(slots, steps, strict=True):
        box = FancyBboxPatch(
            (position, 0.27), 0.25, 0.42, boxstyle="round,pad=0.012",
            transform=fig.transFigure, facecolor="#eff3ff", edgecolor="none",
        )
        fig.add_artist(box)
        fig.text(position + 0.018, 0.61, fill(label, 20), va="top", color=BLUE,
                 fontsize=14, weight="bold")
        fig.text(position + 0.018, 0.48, fill(detail, 23), va="top", color=INK,
                 fontsize=11, linespacing=1.35)
    for position in (0.335, 0.635):
        fig.text(position, 0.48, "→", color="#8fafff", ha="center", size=18)
    fig.savefig(directory / "workflow.png", dpi=128)
    plt.close(fig)


def video(title, takeaway, directory):
    """Make a silent 15-second walkthrough from two figures and a takeaway."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is required to render the walkthrough video.")
    with tempfile.TemporaryDirectory() as work:
        card = Path(work) / "takeaway.png"
        fig = plt.figure(figsize=(10, 5.625), facecolor=INK)
        fig.text(0.07, 0.83, title, color="white", fontsize=24, weight="bold")
        fig.text(0.07, 0.62, fill(takeaway, 53), color="#e7edff", fontsize=19,
                 va="top", linespacing=1.4)
        fig.savefig(card, dpi=128)
        plt.close(fig)
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        for slide in (directory / "workflow.png", directory / "results.png", card):
            command.extend(["-loop", "1", "-framerate", "12", "-t", "5", "-i", str(slide)])
        command.extend([
            "-filter_complex_threads", "1", "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[out]",
            "-map", "[out]", "-c:v", "libx264", "-threads", "2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(directory / "demo.mp4"),
        ])
        subprocess.run(command, check=True)


def publish(report, title, steps, chart_title, draw, takeaway, *, make_video=False,
            directory=ROOT / "artifacts"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_chart(chart_title, draw, directory)
    workflow(title, steps, directory)
    if make_video:
        video(title, takeaway, directory)
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
