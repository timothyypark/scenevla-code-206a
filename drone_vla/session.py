"""Repeated manual sessions using the existing RC transport and Betaflight owner."""

import gc
import json
import logging
import resource
import signal
import subprocess
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from bf_sitl import runtime

from drone_vla.rates import configure, fingerprint
from drone_vla.recording import Episode
from drone_vla.scene import Scene
from drone_vla.timing import Timing
from drone_vla.transport import COMMAND_PORT, IDLE, Receiver
from drone_vla.viewer import PilotView
from flightstack_sim.firmware import Firmware


def run(
    scene: Scene,
    plant: Any,
    cameras: Any,
    contacts: Any,
    output: Path,
    app: Any,
    duration: float,
    *,
    source: str = "auto",
    display_hz: float = 25.0,
    reference: dict[str, Any],
    viewer: PilotView,
) -> dict[str, Any]:
    ipc = Receiver(source, scene.settings["control_timeout_s"])
    firmware = Firmware(runtime.elf(), output / "sitl", False)
    repository = Path(__file__).resolve().parents[1]
    manifest = {
        "schema": "manual_betaflight_episode_v2",
        "scene": scene.settings,
        "gate_layout": scene.gate_report,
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
    next_record = 0.0
    next_step = time.monotonic()
    timing = Timing()
    rate_profile: dict[str, Any] = {}
    rates_locked = bool(reference)
    warning = ""
    rtf = fps = 0.0
    report_wall, report_sim, rendered = time.monotonic(), 0.0, 0
    last_state: dict[str, Any] = {}
    armed_request = False
    saw_low = False
    gc_started = gc_elapsed = 0.0
    gc_was_enabled = gc.isenabled()

    def gc_timing(phase: str, info: dict[str, int]) -> None:
        nonlocal gc_started, gc_elapsed
        if phase == "start":
            gc_started = time.monotonic()
        else:
            gc_elapsed += time.monotonic() - gc_started

    gc.callbacks.append(gc_timing)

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
        ipc.saw_low = False
        if gc_was_enabled:
            gc.enable()
            gc.collect()
        print("VLA_EPISODE_END", outcome, flush=True)

    try:
        # Kit's large cyclic graph can pause all Python threads for >200 ms.
        # Collect while disarmed; reference-counted objects still free in flight.
        gc.collect()
        with firmware:
            rate_profile = configure(firmware.monitor, reference)
            (output / "profile_comparison.json").write_text(
                json.dumps(rate_profile, indent=2)
            )
            print("VLA_RC_READY", COMMAND_PORT, flush=True)
            while (
                not stopped
                and app.is_running()
                and (not duration or time.monotonic() - started < duration)
            ):
                tick = time.monotonic()
                gc_elapsed = 0.0
                physics_elapsed = render_elapsed = camera_sync = camera_update = (
                    readback
                ) = 0.0
                step_dt = 0.0
                contact_elapsed = 0.0
                actions = viewer.consume()
                if "disarm" in actions and armed_request:
                    finish("disarmed")
                if cameras.pilot and actions & {"fov", "tilt_up", "tilt_down"}:
                    fov = (
                        (115.0 if cameras.hfov_deg == 90 else 90.0)
                        if "fov" in actions
                        else cameras.hfov_deg
                    )
                    tilt = min(
                        60,
                        max(
                            0,
                            cameras.uptilt_deg
                            + 5 * (("tilt_up" in actions) - ("tilt_down" in actions)),
                        ),
                    )
                    cameras.set_view(fov, tilt)
                    if episode is not None:
                        episode.event(
                            "camera_changed", plant.t, hfov_deg=fov, uptilt_deg=tilt
                        )
                message = ipc.receive()
                if message:
                    if episode is not None:
                        episode.input(message, plant.t, message["received_wall"])
                    if ipc.frame[4] < 1600:
                        saw_low = True
                    requested = ipc.metadata.get("reference_rates", {})
                    if (
                        requested
                        and fingerprint(requested) != rate_profile["reference_hash"]
                    ):
                        if (
                            not rates_locked
                            and phase == "waiting"
                            and not armed_request
                            and ipc.frame[4] < 1600
                        ):
                            rate_profile = configure(firmware.monitor, requested)
                            rates_locked = True
                            (output / "profile_comparison.json").write_text(
                                json.dumps(rate_profile, indent=2)
                            )
                        else:
                            warning = "Rate profile locked: disarm and restart simulator to change it"
                    preset = ipc.packet.get("sample", {}).get("preset", -1)
                    cycle = rate_profile["reference"].get("preset_cycle", [])
                    if (
                        preset >= 0
                        and cycle
                        and cycle[min(preset, len(cycle) - 1)] != rate_profile["name"]
                    ):
                        warning = "Preset switch differs: active firmware profile remains locked"
                    if message.get("stop") and armed_request:
                        finish("disarmed")
                    if (
                        message.get("reset")
                        and ipc.frame[4] < 1600
                        and not firmware.armed
                    ):
                        if episode is not None:
                            finish("reset")
                        plant.reset_fixture()
                        contacts.reset()
                        phase, released, saw_low, armed_request = (
                            "waiting",
                            False,
                            True,
                            False,
                        )
                        print("VLA_RESET_READY", flush=True)
                if (
                    "reset" in actions
                    and not firmware.armed
                    and ipc.current(time.monotonic())[4] < 1600
                ):
                    if episode is not None:
                        finish("reset")
                    plant.reset_fixture()
                    contacts.reset()
                    phase, released, saw_low, armed_request = (
                        "waiting",
                        False,
                        True,
                        False,
                    )
                now = time.monotonic()
                stale = now - ipc.sample_at > ipc.timeout
                frame = ipc.current(now)
                if phase == "ended" or not saw_low:
                    frame = IDLE.copy()
                if phase == "waiting" and frame[4] >= 1600 and not armed_request:
                    if frame[2] > 1050 or not ipc.saw_low:
                        warning = "Arm rejected: throttle low, then ARM off/on"
                        frame, saw_low, ipc.saw_low = IDLE.copy(), False, False
                    else:
                        gc.disable()
                        manifest.update(
                            control_source=ipc.packet.get("source", "external"),
                            input_calibration=ipc.metadata,
                            rate_profile=rate_profile,
                            camera=cameras.calibration,
                            T_body_camera_optical=cameras.body_from_camera.tolist(),
                        )
                        episode = Episode(
                            output / f"episode_{len(summaries):06d}", manifest
                        )
                        assert episode is not None
                        episode.event("arm_requested", plant.t)
                        episode.input(message, plant.t, tick)
                        armed_request, rates_locked = True, True
                        warning = ""
                firmware.commands.update(frame, ipc.sample_at)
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
                    next_step = time.monotonic()
                    report_wall, report_sim, rendered = next_step, plant.t, 0
                    assert episode is not None
                    episode.event("fixture_released", plant.t)
                    episode.sample(plant.state(), plant.specific_force, frame, motors)
                if released:
                    assert episode is not None and firmware.received > 0
                    # Absolute deadlines recover render time without changing dt or
                    # running PhysX on a background thread. Firmware stays asynchronous.
                    delay = next_step - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    physics_start = time.monotonic()
                    plant.step(motors)
                    physics_elapsed = time.monotonic() - physics_start
                    step_dt = plant.dt
                    next_step += plant.dt
                    episode.sample(
                        plant.state(),
                        plant.specific_force,
                        frame,
                        motors,
                        input_seq=ipc.seq,
                        input_age_s=time.monotonic() - ipc.sample_at,
                        motor_age_s=time.monotonic() - firmware.last_motor_at,
                    )
                    contact_start = time.monotonic()
                    contacts.update(plant.dt, force_recompute=True)
                    contact = float(contacts.data.net_forces_w.norm().item()) > 1e-5
                    outside = scene.outside_net(plant.p, plant.rotation.as_matrix())
                    contact_elapsed = time.monotonic() - contact_start
                    assert np.isfinite(plant.state().to_vector()).all()
                    if contact or outside:
                        episode.event(
                            "collision",
                            plant.t,
                            physics_contact=contact,
                            net_boundary=outside,
                            position=plant.p.tolist(),
                            collision_object="unknown" if contact else "net_boundary",
                        )
                        finish("collision")
                    elif time.monotonic() - next_step > ipc.timeout:
                        warning = "Physics fell more than 200 ms behind wall time"
                        # Report this as a qualification failure. RC/motor watchdogs
                        # still disarm on stale input; clock lag alone is not RC loss.
                if time.monotonic() >= next_capture or "screenshot" in actions:
                    capture_start = time.monotonic()
                    cameras.render_view(plant.sim.render)
                    rendered += 1
                    record = (
                        released
                        and episode is not None
                        and capture_start >= next_record
                    )
                    if record or "screenshot" in actions:
                        rgb = cameras.read_rgb()
                    if "screenshot" in actions:
                        import cv2

                        cv2.imwrite(
                            str(output / f"screenshot_{time.time_ns()}.png"),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        )
                    if record:
                        assert episode is not None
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
                            camera=cameras.calibration,
                            mount=cameras.body_from_camera,
                            input_seq=ipc.seq,
                        )
                        assert not episode.error, episode.error
                        next_record = max(
                            next_record + 1 / scene.settings["capture_hz"],
                            capture_start,
                        )
                    camera_sync = cameras.timings["camera_sync_s"]
                    render_elapsed = cameras.timings["render_s"]
                    camera_update = cameras.timings.get("camera_update_s", 0)
                    readback = cameras.timings.get("readback_s", 0)
                    next_capture = capture_start + 1 / display_hz
                    if next_capture < time.monotonic():
                        if episode is not None and released:
                            episode.event("capture_deadline_missed", plant.t)
                        next_capture = time.monotonic()
                state = plant.state()
                report_now = time.monotonic()
                if report_now - report_wall >= 1:
                    rtf = (plant.t - report_sim) / (report_now - report_wall)
                    fps = rendered / (report_now - report_wall)
                    report_wall, report_sim, rendered = report_now, plant.t, 0
                last_state = {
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
                    "wall": time.monotonic(),
                    "rtf": rtf,
                    "fps": fps,
                    "control_source": ipc.packet.get("source", "none"),
                    "input_state": "failsafe"
                    if stale
                    else ipc.packet.get("input_state", "connected"),
                    "throttle_percent": (frame[2] - 1000) / 10,
                    "rate_profile": {
                        key: rate_profile[key]
                        for key in ("name", "reference_hash", "locked")
                    },
                    "warning": warning or ("Input expired" if stale else ""),
                    "metadata_received": bool(ipc.metadata),
                }
                ipc.send(last_state)
                if render_elapsed:
                    viewer.update(last_state)
                if not released:
                    time.sleep(max(0, plant.dt - (time.monotonic() - tick)))
                timing.add(
                    wall=tick,
                    simulation=plant.t,
                    powered=float(step_dt > 0 and released),
                    step_dt_s=step_dt,
                    loop_s=time.monotonic() - tick,
                    gc_s=gc_elapsed,
                    physics_s=physics_elapsed,
                    contact_s=contact_elapsed,
                    render_s=render_elapsed,
                    camera_sync_s=camera_sync,
                    camera_update_s=camera_update,
                    readback_s=readback,
                    input_age_s=time.monotonic() - ipc.sample_at
                    if ipc.seq >= 0
                    else -1,
                    motor_age_s=time.monotonic() - firmware.last_motor_at,
                    schedule_lag_s=max(0, time.monotonic() - next_step)
                    if released
                    else 0,
                )
            finish("interrupted" if stopped else "session_end")
    except Exception as exc:
        logging.getLogger(__name__).exception("session failed")
        error = repr(exc)
        if episode is not None:
            episode.event("error", plant.t, error=error)
            summaries.append(episode.close("error", plant.t))
        print("VLA_ERROR", error, flush=True)
    finally:
        if gc_was_enabled:
            gc.enable()
        gc.callbacks.remove(gc_timing)
        ipc.close()
        viewer.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    timing_report = timing.save(output)
    return {
        "episodes": summaries,
        "error": error,
        "disarmed_at_exit": firmware.disarmed_at_exit,
        "motor_packets": firmware.received,
        "rc_packets": firmware.rc_packets,
        "rc_max_gap_s": firmware.rc_max_gap,
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "transport": ipc.counts,
        "timing": timing_report,
        "rate_profile": rate_profile,
    }
