from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

from envs import (
    SPECIAL_CONTROL_SCHEMES,
    describe_scheme_action,
    get_scheme_action,
    get_scheme_action_keys,
    get_scheme_active_key_labels,
    get_scheme_instructions,
    has_scheme_manual_input,
    resolve_control_scheme,
)


CONTROL_SCHEMES = ("generic", *SPECIAL_CONTROL_SCHEMES)
_DISCARD = object()
_UNAVAILABLE = object()


class HumanControlAbort(RuntimeError):
    """Raised when the user closes the interactive control window."""


class KeyboardActionMapper:
    def __init__(self, pygame, env_id: str, action_space, control_scheme: str | None = None) -> None:
        """Initialize the keyboard action mapper."""
        if not isinstance(action_space, gym.spaces.Box):
            raise ValueError("human control currently supports only Box action spaces")

        self.pygame = pygame
        self.env_id = env_id
        self.action_space = action_space
        self.low = np.asarray(action_space.low, dtype=np.float32).reshape(-1)
        self.high = np.asarray(action_space.high, dtype=np.float32).reshape(-1)
        self.action_dim = int(np.prod(action_space.shape))
        self.control_scheme = self._resolve_control_scheme(control_scheme)

        self.generic_pairs = [
            ((pygame.K_DOWN,), (pygame.K_UP,), "DOWN", "UP"),
            ((pygame.K_LEFT,), (pygame.K_RIGHT,), "LEFT", "RIGHT"),
            ((pygame.K_s,), (pygame.K_w,), "S", "W"),
            ((pygame.K_d,), (pygame.K_a,), "D", "A"),
            ((pygame.K_u,), (pygame.K_o,), "U", "O"),
            ((pygame.K_n,), (pygame.K_m,), "N", "M"),
        ]
        self.instructions = get_scheme_instructions(self.control_scheme)
        if self.instructions is None:
            if self.action_dim > len(self.generic_pairs):
                raise ValueError(f"no keyboard mapping configured for action_dim={self.action_dim}")
            self.instructions = [
                f"{neg_label:<10} / {pos_label:<10} : action[{dim}]"
                for dim, (_, _, neg_label, pos_label) in enumerate(self.generic_pairs[: self.action_dim])
            ]

    def _resolve_control_scheme(self, control_scheme: str) -> str:
        """Resolve the active keyboard control scheme."""
        return resolve_control_scheme(self.env_id, control_scheme)

    def action_keys(self) -> set[int]:
        """Return the set of keys that control actions in the active scheme."""
        scheme_keys = get_scheme_action_keys(self.control_scheme, self.pygame)
        if scheme_keys is not None:
            return scheme_keys

        keys: set[int] = set()
        for neg_keys, pos_keys, _, _ in self.generic_pairs[: self.action_dim]:
            keys.update(neg_keys)
            keys.update(pos_keys)
        return keys

    def _is_pressed(self, pressed, key: int) -> bool:
        """Return whether one key is pressed for pygame or event-driven states."""
        if isinstance(pressed, set):
            return key in pressed
        if isinstance(pressed, dict):
            return bool(pressed.get(key, False))
        return bool(pressed[key])

    def _pressed_any(self, pressed, keys: tuple[int, ...]) -> bool:
        """Return whether any key in a group is pressed."""
        return any(self._is_pressed(pressed, key) for key in keys)

    def action_from_keys(self, pressed, state=None) -> np.ndarray:
        """Map pressed keys to one continuous action."""
        scheme_action = get_scheme_action(
            self.control_scheme,
            pressed,
            pygame=self.pygame,
            low=self.low,
            high=self.high,
            state=state,
        )
        if scheme_action is not None:
            return scheme_action

        normalized = np.zeros(self.action_dim, dtype=np.float32)
        for dim, (neg_keys, pos_keys, _, _) in enumerate(self.generic_pairs[: self.action_dim]):
            neg = 1.0 if self._pressed_any(pressed, neg_keys) else 0.0
            pos = 1.0 if self._pressed_any(pressed, pos_keys) else 0.0
            normalized[dim] = pos - neg

        centers = (self.low + self.high) / 2.0
        half_ranges = (self.high - self.low) / 2.0
        action = centers + normalized * half_ranges
        return np.clip(action, self.low, self.high).astype(np.float32)

    def has_manual_input(self, pressed) -> bool:
        """Return whether the user is actively pressing action keys."""
        scheme_has_input = has_scheme_manual_input(self.control_scheme, pressed, pygame=self.pygame)
        if scheme_has_input is not None:
            return scheme_has_input

        for neg_keys, pos_keys, _, _ in self.generic_pairs[: self.action_dim]:
            if self._pressed_any(pressed, neg_keys) or self._pressed_any(pressed, pos_keys):
                return True
        return False

    def active_key_labels(self, pressed) -> list[str]:
        """Return display labels for the currently pressed action keys."""
        labels = get_scheme_active_key_labels(self.control_scheme, pressed, pygame=self.pygame)
        if labels is not None:
            return labels

        labels = []
        for neg_keys, pos_keys, neg_label, pos_label in self.generic_pairs[: self.action_dim]:
            if self._pressed_any(pressed, neg_keys):
                labels.append(neg_label)
            if self._pressed_any(pressed, pos_keys):
                labels.append(pos_label)
        return labels


def print_controls(env_id: str, mapper: KeyboardActionMapper) -> None:
    """Print the available keyboard controls."""
    print("\nHuman controls")
    print(f"  env: {env_id}")
    print(f"  scheme: {mapper.control_scheme}")
    print("  Keep keyboard focus on the environment window.")
    for instruction in mapper.instructions:
        print(f"  {instruction}")


def _format_action(action) -> str:
    """Format an action vector for display."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    return "[" + ", ".join(f"{value:+.2f}" for value in arr) + "]"


def _describe_generic_action(action, action_space) -> str:
    """Describe a generic continuous action in words."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    low = np.asarray(action_space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(action_space.high, dtype=np.float32).reshape(-1)
    centers = (low + high) / 2.0
    half_ranges = np.maximum((high - low) / 2.0, 1e-6)
    normalized = np.clip((arr - centers) / half_ranges, -1.0, 1.0)

    parts = []
    for idx, value in enumerate(normalized):
        if abs(float(value)) <= 0.10:
            parts.append(f"axis {idx} off")
        else:
            direction = "positive" if value > 0 else "negative"
            magnitude = abs(float(value))
            if magnitude < 0.10:
                strength = "off"
            elif magnitude < 0.35:
                strength = "light"
            elif magnitude < 0.70:
                strength = "medium"
            else:
                strength = "strong"
            parts.append(f"axis {idx} {direction} {strength}")
    return " | ".join(parts)


def _compact_action_description(text: str, max_len: int = 52) -> str:
    """Shorten a long action description for UI use."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _describe_action_for_user(action, *, env_id: str, control_scheme: str, action_space) -> str:
    """Describe an action using the current control scheme."""
    scheme = resolve_control_scheme(env_id, control_scheme)
    special_description = describe_scheme_action(scheme, action)
    if special_description is not None:
        return special_description
    return _describe_generic_action(action, action_space)


class HumanController:
    """Shared pygame-backed human controller for demos, takeover, and requery."""

    def __init__(self, env_id: str, action_space, control_scheme: str | None = None) -> None:
        """Initialize the shared pygame-backed human controller."""
        try:
            import pygame
        except ImportError as exc:
            raise RuntimeError("pygame is required for human-controlled interaction") from exc

        self.pygame = pygame
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self.env_id = env_id
        self.action_space = action_space
        self.mapper = KeyboardActionMapper(pygame, env_id, action_space, control_scheme=control_scheme)
        self.clock = pygame.time.Clock()
        self._title_font = pygame.font.SysFont("Menlo", 18, bold=True)
        self._body_font = pygame.font.SysFont("Menlo", 14)
        self._last_caption = ""

    @property
    def control_scheme(self) -> str:
        """Return the active control scheme."""
        return self.mapper.control_scheme

    @property
    def instructions(self) -> list[str]:
        """Return the current control instructions."""
        return list(self.mapper.instructions)

    def describe_action(self, action, *, compact: bool = False) -> str:
        """Return a user-facing description for one action."""
        description = _describe_action_for_user(
            action,
            env_id=self.env_id,
            control_scheme=self.control_scheme,
            action_space=self.action_space,
        )
        return _compact_action_description(description) if compact else description

    def _surface(self):
        """Return the active pygame display surface if available."""
        try:
            return self.pygame.display.get_surface()
        except self.pygame.error:
            return None

    def capture_frame(self) -> np.ndarray | None:
        """Capture the current pygame surface as an image."""
        surface = self._surface()
        if surface is None:
            return None
        try:
            frame = self.pygame.surfarray.array3d(surface)
        except self.pygame.error:
            return None
        return np.transpose(frame, (1, 0, 2)).copy()

    def _set_caption(self, text: str) -> None:
        """Update the pygame window caption when it changes."""
        if text == self._last_caption:
            return
        try:
            self.pygame.display.set_caption(text)
            self._last_caption = text
        except self.pygame.error:
            return

    def poll_events(self):
        """Poll pygame events and detect window close requests."""
        try:
            events = list(self.pygame.event.get())
        except self.pygame.error as exc:
            raise HumanControlAbort("pygame input is unavailable") from exc
        quit_requested = any(event.type == self.pygame.QUIT for event in events)
        return events, quit_requested

    def collection_flags(self) -> tuple[bool, bool]:
        """Read stop or discard flags during demo collection."""
        stop_requested = False
        discard_episode = False
        events, quit_requested = self.poll_events()
        if quit_requested:
            return True, True
        for event in events:
            if event.type != self.pygame.KEYDOWN:
                continue
            if event.key == self.pygame.K_ESCAPE:
                stop_requested = True
                discard_episode = True
            elif event.key == self.pygame.K_TAB:
                discard_episode = True
        return stop_requested, discard_episode

    def current_action(
        self,
        *,
        caption: str,
        status_lines: list[str] | None = None,
        throttle_fps: int | None = None,
        state=None,
    ) -> np.ndarray:
        """Return the current keyboard action."""
        if throttle_fps is not None and throttle_fps > 0:
            self.throttle(throttle_fps)
        events, quit_requested = self.poll_events()
        if quit_requested:
            raise HumanControlAbort("human control window was closed")
        if status_lines:
            caption = caption + " | " + " | ".join(status_lines[:2])
        self._set_caption(caption)
        pressed = self.pygame.key.get_pressed()
        action = self.mapper.action_from_keys(pressed, state=state)
        return action

    def show_overlay(self, *, title: str, lines: list[str], footer_lines: list[str] | None = None) -> bool:
        """Render a small overlay panel on the environment window."""
        surface = self._surface()
        if surface is None:
            return False

        rendered_title = self._title_font.render(title, True, (255, 255, 255))
        max_panel_width = max(220, min(320, int(surface.get_width() * 0.30)))
        max_text_width = max_panel_width - 24
        wrapped_lines = self._wrap_lines(lines, max_text_width, self._body_font)
        wrapped_footer = self._wrap_lines(footer_lines or [], max_text_width, self._body_font)
        max_total_lines = max(7, int(surface.get_height() / 70))
        if len(wrapped_lines) + len(wrapped_footer) > max_total_lines:
            available_body = max(4, max_total_lines - len(wrapped_footer))
            wrapped_lines = wrapped_lines[:available_body]
            if wrapped_lines:
                wrapped_lines[-1] = wrapped_lines[-1][: max(0, len(wrapped_lines[-1]) - 3)] + "..."
        rendered_lines = [self._body_font.render(line, True, (235, 235, 235)) for line in wrapped_lines]
        rendered_footer = [self._body_font.render(line, True, (180, 220, 255)) for line in wrapped_footer]

        line_height = self._body_font.get_linesize() + 2
        width = max(
            [rendered_title.get_width()]
            + [item.get_width() for item in rendered_lines]
            + [item.get_width() for item in rendered_footer]
            + [260]
        )
        height = (
            18
            + rendered_title.get_height()
            + 10
            + len(rendered_lines) * line_height
            + (10 if rendered_footer else 0)
            + len(rendered_footer) * line_height
            + 18
        )

        panel = self.pygame.Surface((min(width + 24, max_panel_width), height + 24), self.pygame.SRCALPHA)
        panel.fill((14, 18, 24, 225))
        self.pygame.draw.rect(panel, (88, 166, 255, 255), panel.get_rect(), width=2, border_radius=10)

        y = 14
        panel.blit(rendered_title, (12, y))
        y += rendered_title.get_height() + 10
        for item in rendered_lines:
            panel.blit(item, (12, y))
            y += line_height
        if rendered_footer:
            y += 6
            for item in rendered_footer:
                panel.blit(item, (12, y))
                y += line_height

        x = max(12, surface.get_width() - panel.get_width() - 12)
        y = 12
        surface.blit(panel, (x, y))
        try:
            self.pygame.display.update()
        except self.pygame.error:
            return False
        self._set_caption(title)
        return True

    def show_status_bar(
        self,
        *,
        title: str,
        lines: list[str],
        footer: str | None = None,
        background_frame: np.ndarray | None = None,
    ) -> bool:
        """Render a status bar over the environment window."""
        surface = self._surface()
        if surface is None:
            return False

        if background_frame is not None:
            self._draw_background_frame(surface, background_frame)

        width = surface.get_width()
        body_font = self._body_font
        title_font = self._title_font
        max_width = max(220, width - 32)
        body_lines = self._wrap_lines(lines[:5], max_width - 20, body_font)
        body_lines = body_lines[:5]
        footer_lines = self._wrap_lines([footer], max_width - 20, body_font)[:1] if footer else []

        title_surface = title_font.render(title, True, (255, 255, 255))
        body_surfaces = [body_font.render(line, True, (238, 238, 238)) for line in body_lines]
        footer_surfaces = [body_font.render(line, True, (180, 220, 255)) for line in footer_lines]
        line_height = body_font.get_linesize() + 1
        panel_height = (
            10
            + title_surface.get_height()
            + (6 if body_surfaces else 0)
            + len(body_surfaces) * line_height
            + (6 if footer_surfaces else 0)
            + len(footer_surfaces) * line_height
            + 10
        )

        panel = self.pygame.Surface((width - 24, panel_height), self.pygame.SRCALPHA)
        panel.fill((10, 14, 18, 185))
        self.pygame.draw.rect(panel, (88, 166, 255, 220), panel.get_rect(), width=1, border_radius=8)

        y = 8
        panel.blit(title_surface, (10, y))
        y += title_surface.get_height() + 4
        for item in body_surfaces:
            panel.blit(item, (10, y))
            y += line_height
        if footer_surfaces:
            y += 4
            for item in footer_surfaces:
                panel.blit(item, (10, y))
                y += line_height

        surface.blit(panel, (12, max(8, surface.get_height() - panel_height - 12)))
        try:
            self.pygame.display.update()
        except self.pygame.error:
            return False
        self._set_caption(title)
        return True

    def _draw_background_frame(self, surface, frame: np.ndarray | None) -> None:
        """Draw a replay frame behind the current UI overlay."""
        if frame is None:
            return
        try:
            frame_surface = self.pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        except (ValueError, self.pygame.error):
            return
        if frame_surface.get_size() != surface.get_size():
            try:
                frame_surface = self.pygame.transform.smoothscale(frame_surface, surface.get_size())
            except self.pygame.error:
                return
        surface.blit(frame_surface, (0, 0))

    def _wrap_lines(self, lines: list[str], max_width: int, font) -> list[str]:
        """Wrap multiple lines to a target pixel width."""
        wrapped: list[str] = []
        for line in lines:
            wrapped.extend(self._wrap_line(line, max_width, font))
        return wrapped

    def _wrap_line(self, line: str, max_width: int, font) -> list[str]:
        """Wrap one line to a target pixel width."""
        if not line:
            return [""]
        words = line.split(" ")
        if len(words) == 1:
            return self._wrap_token(line, max_width, font)

        chunks: list[str] = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if font.size(candidate)[0] <= max_width:
                current = candidate
                continue
            chunks.extend(self._wrap_token(current, max_width, font))
            current = word
        chunks.extend(self._wrap_token(current, max_width, font))
        return chunks

    def _wrap_token(self, token: str, max_width: int, font) -> list[str]:
        """Wrap one long token to a target pixel width."""
        if font.size(token)[0] <= max_width:
            return [token]

        parts: list[str] = []
        current = ""
        for char in token:
            candidate = current + char
            if current and font.size(candidate)[0] > max_width:
                parts.append(current)
                current = char
            else:
                current = candidate
        if current:
            parts.append(current)
        return parts

    def prompt_single_action(
        self,
        *,
        title: str,
        lines: list[str],
        footer_lines: list[str],
        background_frame: np.ndarray | None = None,
    ):
        """Prompt the user for one action in pygame."""
        shown = False
        while True:
            if not shown:
                self.show_status_bar(
                    title=title,
                    lines=lines,
                    footer=" | ".join(footer_lines),
                    background_frame=background_frame,
                )
                shown = True
            events, quit_requested = self.poll_events()
            if quit_requested:
                return _DISCARD
            for event in events:
                if event.type != self.pygame.KEYDOWN:
                    continue
                if event.key in (self.pygame.K_TAB, self.pygame.K_BACKSPACE):
                    return _DISCARD
                if event.key in (self.pygame.K_RETURN, self.pygame.K_SPACE):
                    pressed = self.pygame.key.get_pressed()
                    return self.mapper.action_from_keys(pressed)
            time.sleep(0.03)

    def wait_for_manual_action(
        self,
        *,
        title: str,
        lines: list[str],
        footer_lines: list[str],
        reference_action=None,
        throttle_fps: int | None = None,
        state=None,
    ) -> np.ndarray:
        """Wait until the user starts pressing an action."""
        base_lines = list(lines)
        if reference_action is not None:
            reference_arr = np.asarray(reference_action, dtype=np.float32).round(2).tolist()
            base_lines.append(f"Robot action: {reference_arr}")
        while True:
            _events, quit_requested = self.poll_events()
            if quit_requested:
                raise HumanControlAbort("human control window was closed")
            pressed = self.pygame.key.get_pressed()
            active_keys = ", ".join(self.mapper.active_key_labels(pressed)) or "none"
            preview_action = self.mapper.action_from_keys(pressed, state=state)
            preview_arr = np.asarray(preview_action, dtype=np.float32).round(2).tolist()
            status_line = f"Keys: {active_keys} | Action: {preview_arr}"
            has_input = self.mapper.has_manual_input(pressed)
            dynamic_lines = [
                *base_lines,
                status_line,
            ]
            self.show_status_bar(title=title, lines=dynamic_lines, footer=" | ".join(footer_lines))
            if has_input:
                return preview_action.copy()
            time.sleep(0.03)

    def play_replay(
        self,
        *,
        frames: list[np.ndarray | None],
        title: str,
        lines: list[str],
        fps: int = 8,
    ) -> None:
        """Play a short replay clip in the environment window."""
        surface = self._surface()
        if surface is None:
            return
        valid_frames = [frame for frame in frames if frame is not None]
        if not valid_frames:
            return

        footer_lines = [
            "Replay of the block selected for requery",
            "The prompt will open after this preview",
        ]
        for idx, frame in enumerate(valid_frames, start=1):
            events, quit_requested = self.poll_events()
            if quit_requested:
                raise HumanControlAbort("human control window was closed")
            self.show_status_bar(
                title=title,
                lines=[*lines, f"Replay frame {idx}/{len(valid_frames)}"],
                footer=" | ".join(footer_lines),
                background_frame=frame,
            )
            self.throttle(fps)

    def throttle(self, fps: int) -> None:
        """Limit the controller update rate to a target FPS."""
        self.clock.tick(fps)


def _console_prompt_single_action(
    *,
    prompt_lines: list[str],
    action_low,
    action_high,
    suggested_action,
):
    """Prompt for one action in the console."""
    low = np.asarray(action_low, dtype=np.float32).reshape(-1)
    high = np.asarray(action_high, dtype=np.float32).reshape(-1)
    print("\n".join(prompt_lines))
    print("  Enter comma-separated action values, or type `discard`.")

    while True:
        raw = input("[requery] action or discard: ").strip().lower()
        if raw in {"discard", "drop", "d"}:
            return _DISCARD
        try:
            values = np.array([float(part.strip()) for part in raw.split(",")], dtype=np.float32)
        except ValueError:
            print("Enter numeric values like `1.0, -0.5` or `discard`.")
            continue
        if values.size != low.size:
            print(f"Expected {low.size} values.")
            continue
        return np.clip(values, low, high).astype(np.float32)


def _console_prompt_choice(*, prompt_lines: list[str], choices: list[dict]):
    """Prompt for one choice in the console."""
    print("\n".join(prompt_lines))
    for idx, choice in enumerate(choices, start=1):
        print(f"  {idx}. {choice['label']}: {choice['description']}")
    print("  Type the option number, or `discard`.")

    while True:
        raw = input("[requery] choice or discard: ").strip().lower()
        if raw in {"discard", "drop", "d"}:
            return _DISCARD
        try:
            choice_idx = int(raw)
        except ValueError:
            print("Enter an option number like `1`, or `discard`.")
            continue
        if 1 <= choice_idx <= len(choices):
            return np.asarray(choices[choice_idx - 1]["action"], dtype=np.float32)
        print(f"Expected a number between 1 and {len(choices)}.")


def _pygame_prompt_single_action(
    *,
    title: str,
    env_id: str,
    control_scheme: str,
    action_space,
    prompt_lines: list[str],
    footer_lines: list[str],
    controller: HumanController | None = None,
    background_frame: np.ndarray | None = None,
):
    """Prompt for one action using pygame UI."""
    if controller is None:
        try:
            controller = HumanController(env_id, action_space, control_scheme=control_scheme)
        except RuntimeError:
            return _UNAVAILABLE

    if controller._surface() is None:
        return _UNAVAILABLE

    print("\n".join(prompt_lines))
    print("  Hold the desired action keys in the environment window, then press ENTER or SPACE.")
    print("  TAB or BACKSPACE discards the whole block.")
    return controller.prompt_single_action(
        title=title,
        lines=prompt_lines,
        footer_lines=footer_lines,
        background_frame=background_frame,
    )


def _pygame_prompt_choice(
    *,
    title: str,
    prompt_lines: list[str],
    footer_lines: list[str],
    choices: list[dict],
    controller: HumanController | None = None,
    background_frame: np.ndarray | None = None,
):
    """Prompt for one action choice using pygame UI."""
    if controller is None:
        return _UNAVAILABLE

    if controller._surface() is None:
        return _UNAVAILABLE

    print("\n".join(prompt_lines))
    for idx, choice in enumerate(choices, start=1):
        print(f"  {idx}. {choice['label']}: {choice['description']}")
    print("  Press a number key to choose, or TAB/BACKSPACE to discard the whole block.")

    shown = False
    key_map = {
        controller.pygame.K_1: 0,
        controller.pygame.K_2: 1,
        controller.pygame.K_3: 2,
        controller.pygame.K_4: 3,
        controller.pygame.K_5: 4,
        controller.pygame.K_6: 5,
        controller.pygame.K_7: 6,
        controller.pygame.K_8: 7,
        controller.pygame.K_9: 8,
        controller.pygame.K_KP1: 0,
        controller.pygame.K_KP2: 1,
        controller.pygame.K_KP3: 2,
        controller.pygame.K_KP4: 3,
        controller.pygame.K_KP5: 4,
        controller.pygame.K_KP6: 5,
        controller.pygame.K_KP7: 6,
        controller.pygame.K_KP8: 7,
        controller.pygame.K_KP9: 8,
    }
    while True:
        if not shown:
            controller.show_status_bar(
                title=title,
                lines=prompt_lines,
                footer=" | ".join(footer_lines),
                background_frame=background_frame,
            )
            shown = True
        events, quit_requested = controller.poll_events()
        if quit_requested:
            return _DISCARD
        for event in events:
            if event.type != controller.pygame.KEYDOWN:
                continue
            if event.key in (controller.pygame.K_TAB, controller.pygame.K_BACKSPACE):
                return _DISCARD
            choice_idx = key_map.get(event.key)
            if choice_idx is None or choice_idx >= len(choices):
                continue
            return np.asarray(choices[choice_idx]["action"], dtype=np.float32)
        time.sleep(0.03)


def _build_requery_step_choices(
    *,
    local_idx: int,
    env_id: str,
    control_scheme: str,
    action_space,
    original_actions,
    candidate_chunks,
) -> list[dict]:
    """Build requery action choices for one step."""
    original_action = np.asarray(original_actions[local_idx], dtype=np.float32)
    choices = [
        {
            "label": "current",
            "description": _describe_action_for_user(
                original_action,
                env_id=env_id,
                control_scheme=control_scheme,
                action_space=action_space,
            ),
            "action": original_action,
        }
    ]
    for candidate_idx, candidate in enumerate(candidate_chunks or [], start=1):
        actions = np.asarray(candidate.get("actions"), dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(-1, 1)
        if local_idx >= actions.shape[0]:
            continue
        choice_action = np.asarray(actions[local_idx], dtype=np.float32)
        sim = candidate.get("similarity")
        source = candidate.get("source", "memory")
        sim_text = f"{float(sim):.3f}" if sim is not None else "n/a"
        action_gap = candidate.get("action_gap")
        reward_gap = candidate.get("reward_gap")
        gap_bits = []
        if action_gap is not None:
            gap_bits.append(f"act_gap={float(action_gap):.2f}")
        if reward_gap is not None:
            gap_bits.append(f"rew_gap={float(reward_gap):.2f}")
        gap_text = " | ".join(gap_bits)
        action_text = _describe_action_for_user(
            choice_action,
            env_id=env_id,
            control_scheme=control_scheme,
            action_space=action_space,
        )
        choices.append(
            {
                "label": f"{source} #{candidate_idx} sim={sim_text}",
                "description": f"{action_text}" + (f" | {gap_text}" if gap_text else ""),
                "action": choice_action,
            }
        )
    return choices[:9]


def prompt_requery_relabel(
    *,
    env_id: str,
    control_scheme: str | None = None,
    start_idx: int,
    block_len: int,
    proposal: str,
    similarity: float,
    reason: str,
    action_space,
    original_actions,
    suggested_actions,
    relabel_mask,
    controller: HumanController | None = None,
    frames: list[np.ndarray | None] | None = None,
    candidate_chunks: list[dict] | None = None,
) -> np.ndarray | None:
    """Run the human requery or relabel prompt."""
    original_actions = np.asarray(original_actions, dtype=np.float32)
    suggested_actions = (
        None if suggested_actions is None else np.asarray(suggested_actions, dtype=np.float32)
    )
    relabel_mask = [bool(flag) for flag in relabel_mask]

    corrected = original_actions.copy()
    relabel_indices = [idx for idx, flag in enumerate(relabel_mask) if flag]
    if not relabel_indices:
        return corrected
    if proposal == "requery" and not candidate_chunks and suggested_actions is not None:
        candidate_chunks = [
            {
                "source": "memory",
                "similarity": similarity,
                "actions": np.asarray(suggested_actions, dtype=np.float32),
            }
        ]

    prompt_tag = "requery" if proposal == "requery" else "correct"
    print(
        f"[{prompt_tag}] paused | block[{start_idx}:{start_idx + block_len}] | "
        f"steps_to_relabel={len(relabel_indices)}",
        flush=True,
    )
    if proposal == "requery":
        print(f"[{prompt_tag}] waiting for a numbered choice in the environment window", flush=True)
    else:
        print(f"[{prompt_tag}] waiting for human action in the environment window", flush=True)

    if controller is not None and frames:
        controller.play_replay(
            frames=frames,
            title="REQUERY PREVIEW" if proposal == "requery" else "CORRECT PREVIEW",
            lines=[
                f"Block {start_idx}:{start_idx + block_len}",
                f"{proposal} | sim {similarity:.3f}",
                f"{(reason or 'memory conflict or noisy step detected')[:52]}",
            ],
        )

    for order_idx, local_idx in enumerate(relabel_indices, start=1):
        step_prompt = [f"Block {start_idx}:{start_idx + block_len} | Step {order_idx}/{len(relabel_indices)}"]
        background_frame = None if not frames or local_idx >= len(frames) else frames[local_idx]
        if proposal == "requery":
            step_prompt.append(f"Choose current action or one memory candidate | sim {similarity:.3f}")
            step_prompt.append("Replay shows the flagged block. Numbered options are per-step action replacements.")
            choices = _build_requery_step_choices(
                local_idx=local_idx,
                env_id=env_id,
                control_scheme=control_scheme,
                action_space=action_space,
                original_actions=original_actions,
                candidate_chunks=candidate_chunks or [],
            )
            overlay_lines = step_prompt + [
                f"{idx}. {_compact_action_description(choice['label'] + ': ' + choice['description'], max_len=68)}"
                for idx, choice in enumerate(choices, start=1)
            ]
            footer_lines = [f"1 = keep current | 2-{len(choices)} = memory candidate | TAB discard"]
            action = _pygame_prompt_choice(
                title="REQUERY SELECT",
                prompt_lines=overlay_lines,
                footer_lines=footer_lines,
                choices=choices,
                controller=controller,
                background_frame=background_frame,
            )
            if action is _UNAVAILABLE:
                action = _console_prompt_choice(prompt_lines=step_prompt, choices=choices)
        else:
            original_desc = _describe_action_for_user(
                original_actions[local_idx],
                env_id=env_id,
                control_scheme=control_scheme,
                action_space=action_space,
            )
            step_prompt.append(f"Orig: {_compact_action_description(original_desc)}")
            if suggested_actions is not None:
                suggested_desc = _describe_action_for_user(
                    suggested_actions[local_idx],
                    env_id=env_id,
                    control_scheme=control_scheme,
                    action_space=action_space,
                )
                step_prompt.append(f"New: {_compact_action_description(suggested_desc)}")

            footer_lines = ["Hold keys | ENTER confirm | TAB discard"]
            if not controller:
                footer_lines.append("Focus env window before entering action")

            action = _pygame_prompt_single_action(
                title="CORRECT ACTION",
                env_id=env_id,
                control_scheme=control_scheme,
                action_space=action_space,
                prompt_lines=step_prompt,
                footer_lines=footer_lines,
                controller=controller,
                background_frame=background_frame,
            )
            if action is _UNAVAILABLE:
                action = _console_prompt_single_action(
                    prompt_lines=step_prompt,
                    action_low=action_space.low,
                    action_high=action_space.high,
                    suggested_action=None if suggested_actions is None else suggested_actions[local_idx],
                )
        if action is _DISCARD:
            return None
        corrected[local_idx] = action

    return corrected
