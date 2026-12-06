"""Audio device lookup by name or index. Pure matching logic is separate from PortAudio so it can be tested."""
from __future__ import annotations


def match_device(devices, hostapis, query, kind, prefer_api="Windows WASAPI"):
    """Return the index of the device matching ``query``.

    devices:  list of dicts as returned by ``sounddevice.query_devices()``
    hostapis: list of dicts as returned by ``sounddevice.query_hostapis()``
    query:    an int / digit string (device index) or a name. Name matching is case-insensitive:
              an exact name wins over a substring, and ``prefer_api`` wins over other host APIs
              (so "Razer" does not resolve to an MME or DirectSound duplicate of the same endpoint).
    kind:     "input" or "output"
    """
    chan = f"max_{kind}_channels"
    if isinstance(query, int) or str(query).isdigit():
        i = int(query)
        if 0 <= i < len(devices) and devices[i][chan] > 0:
            return i
        raise LookupError(f"device index {i} is not a usable {kind} device")
    q = str(query).lower()

    def api(d):
        return hostapis[d["hostapi"]]["name"]

    cands = [(i, d) for i, d in enumerate(devices) if d[chan] > 0]
    for exact in (True, False):
        hits = [(i, d) for i, d in cands if (d["name"].lower() == q if exact else q in d["name"].lower())]
        hits.sort(key=lambda t: api(t[1]) != prefer_api)  # stable: preferred API first
        if hits:
            return hits[0][0]
    raise LookupError(f"no {kind} device matches {query!r}. Run: python -m micstudio devices")


def find_device(query, kind):
    import sounddevice as sd
    return match_device(sd.query_devices(), sd.query_hostapis(), query, kind)


def format_devices(devices, hostapis) -> str:
    lines = []
    for i, d in enumerate(devices):
        io = ("in" if d["max_input_channels"] > 0 else "") + ("/out" if d["max_output_channels"] > 0 and d["max_input_channels"] > 0
                                                              else "out" if d["max_output_channels"] > 0 else "")
        lines.append(f"{i:3d}  [{io:6s}] {d['name']}  ({hostapis[d['hostapi']]['name']}, "
                     f"{d['default_samplerate']:.0f} Hz)")
    return "\n".join(lines)


def list_devices() -> str:
    import sounddevice as sd
    return format_devices(sd.query_devices(), sd.query_hostapis())
