"""Local keyboard rate-mode RC publisher using the existing simulator datagrams."""

import curses
import time

from sim.transport import COMMAND_PORT, IDLE, STATE_PORT, Datagram


def console(screen: curses.window) -> None:
    ipc = Datagram(STATE_PORT, COMMAND_PORT)
    screen.nodelay(True)
    frame = IDLE.copy()
    state: dict = {}
    pulses: dict[int, tuple[int, float]] = {}
    reset = False
    try:
        while True:
            now = time.monotonic()
            key = screen.getch()
            if key == 27:
                break
            if key == ord(" "):
                frame, pulses = IDLE.copy(), {}
            if key in (10, 13) and frame[2] <= 1050:
                frame[4] = 1800
            if key == ord("r"):
                frame, pulses, reset = IDLE.copy(), {}, True
            if key in (ord("i"), ord("k")):
                frame[2] = max(
                    1000, min(2000, frame[2] + (10 if key == ord("i") else -10))
                )
            keys = {
                ord("w"): (1, 1600),
                ord("s"): (1, 1400),
                ord("a"): (0, 1400),
                ord("d"): (0, 1600),
                ord("j"): (3, 1400),
                ord("l"): (3, 1600),
            }
            if key in keys:
                channel, value = keys[key]
                pulses[channel] = value, now + 0.15
            for channel in (0, 1, 3):
                value, until = pulses.get(channel, (1500, 0))
                frame[channel] = value if now < until else 1500
            ipc.send({"rc": frame, "reset": reset, "source": "keyboard"})
            reset = False
            state = ipc.receive() or state
            screen.erase()
            lines = [
                "Archer B2 — Betaflight rate mode (local simulation)",
                "Enter: arm at low throttle    Space: disarm    R: reset    Esc: quit",
                "W/S: pitch   A/D: roll   J/L: yaw   I/K: throttle +/-10 us",
                "Rate keys are short pulses; throttle holds until changed.",
                f"RC: {frame[:5]}",
                f"Phase: {state.get('phase', 'waiting for simulator')}",
                f"Armed: {state.get('armed')}  Flags: {state.get('arming_flags')}",
                f"Position: {state.get('position')}",
            ]
            for row, line in enumerate(lines):
                screen.addnstr(row, 0, line, max(1, screen.getmaxyx()[1] - 1))
            screen.refresh()
            time.sleep(0.02)
    finally:
        for _ in range(10):
            ipc.send({"rc": IDLE})
            time.sleep(0.01)
        ipc.close()


def main() -> None:
    curses.wrapper(console)
