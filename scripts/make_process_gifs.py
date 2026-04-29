from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs import make_env


STAGES = [
    ("ROBOT", "policy acts alone"),
    ("FEEDBACK", "noisy expert takeover"),
    ("CHECK", "consistency filter scans the block"),
    ("REQUERY", "ask/auto-select corrected actions"),
    ("COMMIT", "store corrected feedback"),
]

STAGE_COLORS = {
    "ROBOT": (58, 132, 255),
    "FEEDBACK": (245, 139, 55),
    "CHECK": (250, 204, 21),
    "REQUERY": (168, 85, 247),
    "COMMIT": (34, 197, 94),
}

ENV_LABELS = {
    "lunar_lander": "LunarLanderContinuous-v3",
    "panda_pick_and_place": "PandaPickAndPlace-v3",
}

NOISE_SCALE = {
    "lunar_lander": 1.25,
    "panda_pick_and_place": 0.45,
}


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_XL = _font(28)
FONT_LG = _font(22)
FONT_MD = _font(17)
FONT_SM = _font(14)
FONT_XS = _font(12)


def _fmt_action(action: np.ndarray, max_items: int = 4) -> str:
    flat = np.asarray(action, dtype=float).reshape(-1)
    shown = ", ".join(f"{x:+.2f}" for x in flat[:max_items])
    if len(flat) > max_items:
        shown += ", ..."
    return f"[{shown}]"


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        box = draw.textbbox((0, 0), trial, font=font)
        if box[2] - box[0] <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    fill: tuple[int, int, int],
    font: ImageFont.ImageFont = FONT_SM,
) -> None:
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    w = box[2] - box[0] + 20
    h = box[3] - box[1] + 10
    draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=fill)
    draw.text((x + 10, y + 5), text, font=font, fill=(255, 255, 255))


def _render_frame(
    env_frame: np.ndarray,
    *,
    env_key: str,
    stage: str,
    step: int,
    total_steps: int,
    headline: str,
    details: list[str],
    action_lines: list[str],
    gap: float | None = None,
) -> np.ndarray:
    canvas_w, canvas_h = 1080, 680
    header_h = 74
    frame_x, frame_y = 28, 96
    frame_w, frame_h = 720, 480
    panel_x, panel_y = 780, 96
    panel_w, panel_h = 272, 480
    color = STAGE_COLORS[stage]

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 18, 25))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, canvas_w, header_h), fill=(23, 28, 38))
    draw.text((28, 20), ENV_LABELS[env_key], font=FONT_XL, fill=(248, 250, 252))
    _draw_pill(draw, (690, 22), f"{stage}: {dict(STAGES)[stage]}", fill=color, font=FONT_MD)

    image = Image.fromarray(np.asarray(env_frame, dtype=np.uint8)).convert("RGB")
    image.thumbnail((frame_w, frame_h), Image.Resampling.LANCZOS)
    pasted = Image.new("RGB", (frame_w, frame_h), (5, 8, 12))
    px = (frame_w - image.width) // 2
    py = (frame_h - image.height) // 2
    pasted.paste(image, (px, py))
    canvas.paste(pasted, (frame_x, frame_y))
    draw.rounded_rectangle(
        (frame_x - 4, frame_y - 4, frame_x + frame_w + 4, frame_y + frame_h + 4),
        radius=12,
        outline=color,
        width=5,
    )

    draw.rounded_rectangle(
        (panel_x, panel_y, panel_x + panel_w, panel_y + panel_h),
        radius=12,
        fill=(28, 35, 48),
        outline=(55, 65, 81),
        width=2,
    )
    draw.text((panel_x + 18, panel_y + 16), "Consistency-IL flow", font=FONT_LG, fill=(248, 250, 252))

    y = panel_y + 58
    for idx, (name, sub) in enumerate(STAGES, 1):
        active = name == stage
        dot_color = STAGE_COLORS[name] if active else (75, 85, 99)
        text_color = (255, 255, 255) if active else (180, 190, 205)
        draw.ellipse((panel_x + 18, y + 5, panel_x + 34, y + 21), fill=dot_color)
        draw.text((panel_x + 44, y), f"{idx}. {name}", font=FONT_MD, fill=text_color)
        draw.text((panel_x + 44, y + 22), sub, font=FONT_XS, fill=(145, 158, 177))
        y += 54

    draw.line((panel_x + 18, y + 2, panel_x + panel_w - 18, y + 2), fill=(63, 74, 91), width=1)
    y += 18
    for line in _wrap_text(draw, headline, FONT_MD, panel_w - 36):
        draw.text((panel_x + 18, y), line, font=FONT_MD, fill=(248, 250, 252))
        y += 22
    y += 6
    for detail in details:
        for line in _wrap_text(draw, detail, FONT_SM, panel_w - 36):
            draw.text((panel_x + 18, y), line, font=FONT_SM, fill=(203, 213, 225))
            y += 19
    if gap is not None:
        y += 4
        draw.text((panel_x + 18, y), f"action gap: {gap:.2f}", font=FONT_SM, fill=(250, 204, 21))

    action_y = 602
    draw.rounded_rectangle((28, action_y, 1052, 606), radius=10, fill=(24, 30, 41))
    x = 44
    for line in action_lines[:4]:
        draw.text((x, action_y + 13), line, font=FONT_SM, fill=(226, 232, 240))
        box = draw.textbbox((x, action_y + 13), line, font=FONT_SM)
        x = box[2] + 32

    progress_w = 1024
    draw.rectangle((28, 650, 28 + progress_w, 654), fill=(51, 65, 85))
    draw.rectangle((28, 650, 28 + int(progress_w * step / max(1, total_steps)), 654), fill=color)

    return np.asarray(canvas)


def _robot_action(clean: np.ndarray, low: np.ndarray, high: np.ndarray, step: int) -> np.ndarray:
    clean = np.asarray(clean, dtype=np.float32)
    phase = np.sin(step * 0.7)
    bias = np.linspace(-0.25, 0.25, clean.size, dtype=np.float32) * phase
    return np.clip(0.28 * clean + bias, low, high).astype(np.float32)


def _noisy_action(clean: np.ndarray, low: np.ndarray, high: np.ndarray, env_key: str, step: int) -> np.ndarray:
    clean = np.asarray(clean, dtype=np.float32)
    scale = NOISE_SCALE[env_key]
    pattern = np.array([1.0, -0.75, 0.65, -0.55, 0.45, -0.35], dtype=np.float32)
    signed = np.roll(pattern[: clean.size], step % clean.size)
    signed *= -1.0 if step % 2 else 1.0
    return np.clip(clean + scale * signed, low, high).astype(np.float32)


def _append_freeze(
    frames: list[np.ndarray],
    frame: np.ndarray,
    *,
    env_key: str,
    stage: str,
    start_step: int,
    total_steps: int,
    n: int,
    headline: str,
    details: list[str],
    action_lines: list[str],
    gap: float | None = None,
) -> int:
    step = start_step
    for _ in range(n):
        step += 1
        frames.append(
            _render_frame(
                frame,
                env_key=env_key,
                stage=stage,
                step=step,
                total_steps=total_steps,
                headline=headline,
                details=details,
                action_lines=action_lines,
                gap=gap,
            )
        )
    return step


def make_gif(env_key: str, out_dir: Path, *, seed: int, fps: float) -> Path:
    env = make_env(env_key, render_mode="rgb_array")
    frames: list[np.ndarray] = []
    state, _ = env.reset(seed=seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)
    total_steps = 84
    step = 0
    last_clean = np.zeros_like(low)
    last_noisy = np.zeros_like(low)
    last_gap = 0.0

    try:
        for local in range(14):
            frame = env.render()
            clean = np.asarray(env.expert_fn(state), dtype=np.float32)
            action = _robot_action(clean, low, high, local)
            step += 1
            frames.append(
                _render_frame(
                    frame,
                    env_key=env_key,
                    stage="ROBOT",
                    step=step,
                    total_steps=total_steps,
                    headline="Robot policy controls the environment.",
                    details=["The policy is imperfect, so novelty/risk can trigger expert feedback."],
                    action_lines=[f"policy {_fmt_action(action)}", f"expert hint {_fmt_action(clean)}"],
                )
            )
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                state, _ = env.reset(seed=seed + 1)

        noisy_block = []
        clean_block = []
        for local in range(14):
            frame = env.render()
            clean = np.asarray(env.expert_fn(state), dtype=np.float32)
            noisy = _noisy_action(clean, low, high, env_key, local)
            gap = float(np.linalg.norm(noisy - clean))
            noisy_block.append(noisy)
            clean_block.append(clean)
            last_clean = clean
            last_noisy = noisy
            last_gap = gap
            step += 1
            frames.append(
                _render_frame(
                    frame,
                    env_key=env_key,
                    stage="FEEDBACK",
                    step=step,
                    total_steps=total_steps,
                    headline="Expert takeover provides feedback, but the action is noisy.",
                    details=["The environment receives the noisy feedback action for this takeover block."],
                    action_lines=[f"clean {_fmt_action(clean)}", f"noisy {_fmt_action(noisy)}"],
                    gap=gap,
                )
            )
            state, _, terminated, truncated, _ = env.step(noisy)
            if terminated or truncated:
                state, _ = env.reset(seed=seed + 2)

        frame = env.render()
        mean_gap = float(np.mean([np.linalg.norm(n - c) for n, c in zip(noisy_block, clean_block)]))
        step = _append_freeze(
            frames,
            frame,
            env_key=env_key,
            stage="CHECK",
            start_step=step,
            total_steps=total_steps,
            n=14,
            headline="Consistency check finds a mismatch in the feedback block.",
            details=["The noisy block is compared with clean expert actions and segment memory."],
            action_lines=[f"last noisy {_fmt_action(last_noisy)}", f"clean ref {_fmt_action(last_clean)}"],
            gap=mean_gap,
        )

        step = _append_freeze(
            frames,
            frame,
            env_key=env_key,
            stage="REQUERY",
            start_step=step,
            total_steps=total_steps,
            n=18,
            headline="Requery selects the corrected action segment.",
            details=["In auto mode this uses the clean expert or best matching memory action instead of keeping noise."],
            action_lines=[f"replace {_fmt_action(last_noisy)}", f"with {_fmt_action(last_clean)}"],
            gap=last_gap,
        )

        for local in range(18):
            frame = env.render()
            clean = np.asarray(env.expert_fn(state), dtype=np.float32)
            step += 1
            frames.append(
                _render_frame(
                    frame,
                    env_key=env_key,
                    stage="COMMIT",
                    step=step,
                    total_steps=total_steps,
                    headline="Corrected feedback is committed.",
                    details=["The corrected segment is added to D_human and segment memory for later comparisons."],
                    action_lines=[f"committed {_fmt_action(clean)}", "source clarified_expert"],
                )
            )
            state, _, terminated, truncated, _ = env.step(clean)
            if terminated or truncated:
                state, _ = env.reset(seed=seed + 3)
    finally:
        env.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{env_key}_feedback_requery.gif"
    iio.imwrite(out_path, frames, duration=1000.0 / fps, loop=0)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create GIFs that visualize feedback and requery flow.")
    parser.add_argument(
        "--env",
        choices=["lunar_lander", "panda_pick_and_place", "all"],
        default="all",
        help="Environment to render.",
    )
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs" / "visualizations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args(argv)

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    envs = ["lunar_lander", "panda_pick_and_place"] if args.env == "all" else [args.env]
    for index, env_key in enumerate(envs):
        path = make_gif(env_key, args.out_dir, seed=args.seed + index * 100, fps=args.fps)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
