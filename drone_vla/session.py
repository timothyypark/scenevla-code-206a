"""Repeated manual sessions using the existing RC transport and Betaflight owner."""

import logging
import signal
import subprocess
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from bf_sitl import runtime
from sim.transport import COMMAND_PORT, IDLE, STATE_PORT, Commands, Datagram

from drone_vla.recording import Episode
from drone_vla.scene import Scene
from flightstack_sim.firmware import Firmware


def run(
    scene: Scene,
    plant: Any,
    cameras: Any,
    contacts: Any,
    output: Path,
    app: Any,
    duration: float,
) -> dict[str, Any]:
    incoming = Commands(timeout=scene.settings["control_timeout_s"])
    ipc = Datagram(COMMAND_PORT, STATE_PORT)
    firmware = Firmware(runtime.elf(), output / "sitl", False)
    repository = Path(__file__).resolve().parents[1]
    manifest = {
        "schema": "manual_betaflight_episode_v1",
        "scene": scene.settings,
        "world_frame": "ENU",
        "body_frame": "FLU",
        "quaternion": "wxyz",
        "camera": cameras.calibration,
        "T_body_camera_optical": cameras.body_from_camera.tolist(),
        "physics_dt_s": plant.dt,
        "control_source": "external_rc",
        "firmware": "Betaflight 4.4.3 SITL",
        "firmware_sha256": sha256(runtime.elf().read_bytes()).hexdigest(),
        "eeprom_sha256": sha256(runtime.packaged_eeprom().read_bytes()).hexdigest(),
        "runtime": {
            name: version(name) for name in ("isaacsim", "isaaclab", "torch", "numpy")
        },
        "repository_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "implementation_sha256": {
            str(path.relative_to(repository)): sha256(path.read_bytes()).hexdigest()
            for package in ("drone_vla", "flightstack_sim")
            for path in sorted((repository / package).glob("*.py"))
        },
        "scene_config_sha256": sha256(scene.path.read_bytes()).hexdigest(),
        "composite_sha256": sha256(scene.composite.read_bytes()).hexdigest(),
        "composite_provenance_sha256": sha256(
            scene.composite.with_suffix(".json").read_bytes()
        ).hexdigest(),
        "body_mass_kg": plant.model.mass,
        "body_inertia_kg_m2": plant.model.inertia.tolist(),
        "hardware_sha256": sha256(
            (
                Path(__file__).resolve().parents[1] / "hardware/archer_b2.yaml"
            ).read_bytes()
        ).hexdigest(),
        "plant_scope": "Alex's measured mass/inertia/loaded lag; existing reduced thrust/drag model",
        "timebase": "asynchronous wall-clock firmware; physics time recorded separately; not lockstep",
        "assets": {
            name: {
                suffix: sha256(
                    (scene.assets / f"{name}{suffix}").read_bytes()
                ).hexdigest()
                for suffix in (".usdz", "_sim.usd", ".json")
            }
            for name in ("nighttime_walk", "christmas_dog", "christmas_dino")
        },
    }
    episode: Episode | None = None
    summaries: list[dict[str, Any]] = []
    phase = "waiting"
    released = False
    stopped = False
    error = ""
    started = time.monotonic()
    next_status = next_capture = 0.0
    armed_request = False
    saw_low = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopped
        stopped = True

    previous = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }

    def finish(outcome: str) -> None:
        nonlocal episode, phase, released, saw_low, armed_request
        firmware.commands.touch(IDLE)
        deadline = time.monotonic() + 2
        while firmware.status()[0] and time.monotonic() < deadline:
            firmware.commands.touch(IDLE)
            time.sleep(0.01)
        assert not firmware.armed, "SITL did not acknowledge disarm"
        if episode is not None:
            summaries.append(episode.close(outcome, plant.t))
            episode = None
        phase, released, saw_low, armed_request = "ended", False, False, False
        print("VLA_EPISODE_END", outcome, flush=True)

    try:
        with firmware:
            print("VLA_RC_READY", COMMAND_PORT, flush=True)
            while (
                not stopped
                and app.is_running()
                and (not duration or time.monotonic() - started < duration)
            ):
                tick = time.monotonic()
                message = ipc.receive()
                if message:
                    incoming.update(message["rc"], tick)
                    if episode is not None:
                        episode.input(message, plant.t, tick)
                    if incoming.frame[4] < 1600:
                        saw_low = True
                    if (
                        message.get("reset")
                        and incoming.frame[4] < 1600
                        and not firmware.armed
                    ):
                        if episode is not None:
                            finish("reset")
                        plant.reset_fixture()
                        contacts.reset()
                        incoming.touch(IDLE)
                        phase, released, saw_low, armed_request = (
                            "waiting",
                            False,
                            True,
                            False,
                        )
                        print("VLA_RESET_READY", flush=True)
                stale = tick - incoming.received_at > incoming.timeout
                frame = incoming.current(tick)
                if phase == "ended" or not saw_low:
                    frame = IDLE.copy()
                if phase == "waiting" and frame[4] >= 1600 and not armed_request:
                    assert frame[2] <= 1050, "Arm at minimum throttle"
                    episode = Episode(
                        output / f"episode_{len(summaries):06d}", manifest
                    )
                    assert episode is not None
                    episode.event("arm_requested", plant.t)
                    episode.input(message, plant.t, tick)
                    armed_request = True
                firmware.commands.touch(frame)
                motors = firmware.exchange(plant.state(), plant.specific_force)
                if tick >= next_status:
                    firmware.status()
                    next_status = tick + 0.05
                if firmware.armed and phase == "waiting":
                    assert episode is not None
                    episode.event("armed", plant.t)
                    phase = "armed"
                if armed_request and (stale or frame[4] < 1600):
                    finish("rc_timeout" if stale else "disarmed")
                if phase == "armed" and not firmware.armed:
                    finish("firmware_disarm")
                if phase == "armed" and frame[2] > 1050 and not released:
                    released = True
                    assert episode is not None
                    episode.event("fixture_released", plant.t)
                    episode.sample(plant.state(), plant.specific_force, frame, motors)
                if released:
                    assert episode is not None and firmware.received > 0
                    plant.step(motors)
                    episode.sample(plant.state(), plant.specific_force, frame, motors)
                    contacts.update(plant.dt, force_recompute=True)
                    contact = float(contacts.data.net_forces_w.norm().item()) > 1e-5
                    outside = scene.outside_net(plant.p, plant.rotation.as_matrix())
                    assert np.isfinite(plant.state().to_vector()).all()
                    if contact or outside:
                        episode.event(
                            "collision",
                            plant.t,
                            physics_contact=contact,
                            net_boundary=outside,
                            position=plant.p.tolist(),
                        )
                        finish("collision")
                if tick >= next_capture:
                    capture_start = time.monotonic()
                    rgb = cameras.capture_rgb(plant.sim.render)
                    if released and episode is not None:
                        pose = np.eye(4)
                        pose[:3, :3], pose[:3, 3] = plant.rotation.as_matrix(), plant.p
                        optical_pose = cameras.optical_pose()
                        assert np.allclose(
                            optical_pose, pose @ cameras.body_from_camera, atol=1e-3
                        ), (
                            f"Camera pose differs from physical mount: sensor={optical_pose.tolist()}, expected={(pose @ cameras.body_from_camera).tolist()}"
                        )
                        episode.frame(
                            rgb,
                            plant.t,
                            optical_pose,
                            time.monotonic() - capture_start,
                        )
                        assert not episode.error, episode.error
                    period = 1 / scene.settings["capture_hz"]
                    next_capture = (
                        next_capture + period
                        if next_capture
                        else capture_start + period
                    )
                    if next_capture < time.monotonic():
                        if episode is not None and released:
                            episode.event("capture_deadline_missed", plant.t)
                        next_capture = time.monotonic() + period
                state = plant.state()
                ipc.send(
                    {
                        "stamp": state.stamp,
                        "position": state.position.tolist(),
                        "orientation": state.orientation.tolist(),
                        "velocity": state.velocity.tolist(),
                        "rates": state.body_rates.tolist(),
                        "specific_force": plant.specific_force.tolist(),
                        "motors": motors.tolist(),
                        "armed": firmware.armed,
                        "arming_flags": firmware.flags,
                        "released": released,
                        "phase": phase,
                        "backend": "isaac51_splat_betaflight",
                    }
                )
                time.sleep(max(0, plant.dt - (time.monotonic() - tick)))
            finish("interrupted" if stopped else "session_end")
    except Exception as exc:
        logging.getLogger(__name__).exception("session failed")
        error = repr(exc)
        if episode is not None:
            episode.event("error", plant.t, error=error)
            summaries.append(episode.close("error", plant.t))
        print("VLA_ERROR", error, flush=True)
    finally:
        ipc.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return {
        "episodes": summaries,
        "error": error,
        "disarmed_at_exit": firmware.disarmed_at_exit,
        "motor_packets": firmware.received,
        "rc_packets": firmware.rc_packets,
        "rc_max_gap_s": firmware.rc_max_gap,
    }
