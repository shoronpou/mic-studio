import pytest

from micstudio.devices import format_devices, match_device

APIS = [{"name": "MME"}, {"name": "Windows WASAPI"}]


def dev(name, api, n_in=0, n_out=0):
    return {"name": name, "hostapi": api, "max_input_channels": n_in, "max_output_channels": n_out, "default_samplerate": 48000.0}


DEVICES = [
    dev("Microphone (Razer Barracuda X Chroma)", 0, n_in=1),        # 0 MME
    dev("Microphone (Razer Barracuda X Chroma)", 1, n_in=1),        # 1 WASAPI
    dev("Speakers (Realtek)", 1, n_out=2),                          # 2
    dev("CABLE Input (VB-Audio Virtual Cable)", 0, n_out=2),        # 3 MME
    dev("CABLE Input (VB-Audio Virtual Cable)", 1, n_out=2),        # 4 WASAPI
    dev("CABLE Output (VB-Audio Virtual Cable)", 1, n_in=2),        # 5
]


def test_substring_match_prefers_wasapi():
    assert match_device(DEVICES, APIS, "Razer Barracuda", "input") == 1


def test_match_is_case_insensitive():
    assert match_device(DEVICES, APIS, "razer", "input") == 1


def test_direction_is_respected():
    assert match_device(DEVICES, APIS, "CABLE Input", "output") == 4
    assert match_device(DEVICES, APIS, "CABLE Output", "input") == 5
    with pytest.raises(LookupError):
        match_device(DEVICES, APIS, "CABLE Output", "output")


def test_exact_name_beats_substring():
    devices = DEVICES + [dev("CABLE Input", 1, n_out=2)]
    assert match_device(devices, APIS, "CABLE Input", "output") == 6


def test_index_selects_directly_and_checks_direction():
    assert match_device(DEVICES, APIS, 4, "output") == 4
    assert match_device(DEVICES, APIS, "0", "input") == 0
    with pytest.raises(LookupError):
        match_device(DEVICES, APIS, 2, "input")
    with pytest.raises(LookupError):
        match_device(DEVICES, APIS, 99, "input")


def test_unknown_name():
    with pytest.raises(LookupError, match="micstudio devices"):
        match_device(DEVICES, APIS, "Nonexistent", "input")


def test_format_lists_every_device():
    text = format_devices(DEVICES, APIS)
    assert text.count("\n") == len(DEVICES) - 1 and "WASAPI" in text
