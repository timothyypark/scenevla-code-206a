"""Small native Isaac pilot HUD. No second renderer or video IPC."""

import importlib
from typing import Any


class PilotView:
    def __init__(self, enabled: bool, camera: Any) -> None:
        self.enabled, self.camera = enabled, camera
        self.actions: set[str] = set()
        self.text = ""
        if not enabled:
            return
        self.ui: Any = importlib.import_module("omni.ui")
        utility: Any = importlib.import_module("omni.kit.viewport.utility")
        window = utility.get_active_viewport_window()
        self.viewport = window.viewport_api
        self.viewport.camera_path = camera.arducam.cfg.prim_path
        self.frame = window.get_frame("vla_pilot")
        with self.frame, self.ui.VStack():
            with self.ui.HStack(height=115):
                self.label = self.ui.Label(
                    "Waiting for controller",
                    width=530,
                    alignment=self.ui.Alignment.LEFT_TOP,
                    style={"font_size": 16, "color": 0xFFFFFFFF},
                )
                self.ui.Spacer()
            self.ui.Spacer()
        self.input: Any = importlib.import_module("carb.input")
        appwindow: Any = importlib.import_module("omni.appwindow")
        self.keyboard = appwindow.get_default_app_window().get_keyboard()
        self.interface = self.input.acquire_input_interface()
        self.subscription = self.interface.subscribe_to_keyboard_events(
            self.keyboard, self.key
        )

    def key(self, event: Any, *args: Any) -> bool:
        if event.type != self.input.KeyboardEventType.KEY_PRESS:
            return True
        mapping = {
            "R": "reset",
            "SPACE": "disarm",
            "F": "fov",
            "LEFT_BRACKET": "tilt_down",
            "RIGHT_BRACKET": "tilt_up",
            "F12": "screenshot",
            "C": "view",
            "TAB": "help",
            "H": "help",
        }
        name = event.input.name
        if name in mapping:
            self.actions.add(mapping[name])
        return True

    def consume(self) -> set[str]:
        actions, self.actions = self.actions, set()
        if self.enabled and "help" in actions:
            self.frame.visible = not self.frame.visible
        if self.enabled and "view" in actions:
            fpv = self.camera.arducam.cfg.prim_path
            self.viewport.camera_path = (
                "/OmniverseKit_Persp" if str(self.viewport.camera_path) == fpv else fpv
            )
        return actions

    def update(self, state: dict[str, Any]) -> None:
        profile = state.get("rate_profile", {}).get("name", "unconfirmed")
        self.text = (
            f"{'ARMED' if state['armed'] else 'DISARMED'}  {state['input_state']}  {state['phase']}\n"
            f"{state['control_source']}  THR {state['throttle_percent']:.0f}%  rates {profile} (locked)\n"
            f"{state['fps']:.1f} FPS  {state['rtf']:.2f}x real time  FOV {self.camera.hfov_deg:.0f}  tilt {self.camera.uptilt_deg:.0f}\n"
            f"{state['warning']}\n"
            "R reset | Space disarm | F FOV | [ ] tilt | C FPV/inspection | F12 screenshot | H HUD"
        )
        if self.enabled:
            self.label.text = self.text

    def close(self) -> None:
        if self.enabled:
            self.interface.unsubscribe_to_keyboard_events(
                self.keyboard, self.subscription
            )
            self.frame.clear()
