"""Record the screen on GNOME (Wayland) to an MKV file, e.g., for the GIF of the README.

Usage: python3 dev/recording/record_screen.py OUT.mkv SECONDS

Asks Mutter's ScreenCast D-Bus API for a PipeWire stream of the primary monitor and encodes
it with GStreamer (x264, scaled to 1280 x 720, 15 frames a second: small, and light enough
for the CPU while the game and its camera tracking run). Stops after SECONDS or
on Ctrl+C, and finishes the file cleanly either way.

Needs the GObject bindings of Python (python3-gi) and GStreamer with pipewiresrc and x264enc
(gstreamer1.0-pipewire, gstreamer1.0-plugins-ugly). Mutter sends a frame only when the screen
changes; record the browser maximized rather than in full screen (F11), which may get no frames.
"""

import signal
import subprocess
import sys

import gi

gi.require_version("Gio", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

try:
    from gi.repository import GLibUnix  # noqa: E402

    signal_add = GLibUnix.signal_add
except ImportError:  # PyGObject before 3.52
    signal_add = GLib.unix_signal_add

NAME = "org.gnome.Mutter.ScreenCast"
WIDTH, HEIGHT, FPS = 1280, 720, 15


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 1

    out, seconds = sys.argv[1], int(sys.argv[2])
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

    def call(path, iface, method, args, reply):
        result = bus.call_sync(
            NAME,
            path,
            f"{NAME}{iface}",
            method,
            args,
            GLib.VariantType(reply) if reply else None,
            Gio.DBusCallFlags.NONE,
            -1,
            None,
        )
        return result.unpack() if result else None

    (session,) = call(
        "/org/gnome/Mutter/ScreenCast",
        "",
        "CreateSession",
        GLib.Variant("(a{sv})", ({},)),
        "(o)",
    )
    # The empty connector is the primary monitor; cursor mode 1 draws the pointer.
    (stream,) = call(
        session,
        ".Session",
        "RecordMonitor",
        GLib.Variant("(sa{sv})", ("", {"cursor-mode": GLib.Variant("u", 1)})),
        "(o)",
    )

    loop = GLib.MainLoop()
    state = {"gst": None}

    def stop(*_):
        gst = state["gst"]
        if gst is not None and gst.poll() is None:
            gst.send_signal(signal.SIGINT)  # gst-launch -e turns it into an end of stream.
            gst.wait(timeout=30)
        call(session, ".Session", "Stop", None, None)
        print(f"Stopped; the recording is in {out}.", flush=True)
        loop.quit()
        return False

    def on_stream_added(_conn, _sender, _path, _iface, _signal, params):
        (node,) = params.unpack()
        pipeline = (
            # Ask Mutter for few frames, shrink them first, and convert the small ones.
            f"pipewiresrc path={node} do-timestamp=true keepalive-time=1000 ! "
            f"video/x-raw,max-framerate={FPS}/1 ! queue leaky=downstream max-size-buffers=2 ! "
            f"videoscale ! video/x-raw,width={WIDTH},height={HEIGHT} ! videoconvert ! "
            f"videorate ! video/x-raw,format=I420,framerate={FPS}/1 ! "
            "queue ! x264enc speed-preset=ultrafast tune=zerolatency key-int-max=30 ! "
            f"matroskamux ! filesink location={out}"
        )
        state["gst"] = subprocess.Popen(
            ["gst-launch-1.0", "-q", "-e", *pipeline.split()],
        )
        print(f"Recording for {seconds} seconds (Ctrl+C stops earlier)...", flush=True)
        GLib.timeout_add_seconds(seconds, stop)

    bus.signal_subscribe(
        NAME,
        f"{NAME}.Stream",
        "PipeWireStreamAdded",
        stream,
        None,
        Gio.DBusSignalFlags.NONE,
        on_stream_added,
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal_add(GLib.PRIORITY_DEFAULT, sig, stop)
    call(session, ".Session", "Start", None, None)
    loop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
