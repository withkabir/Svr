import numpy as np
from audio_engine import get_audio_levels, VOLUME_LEVELS, BASS_LEVELS, TREBLE_LEVELS
from room_state import get_room, get_recent_play_room

def make_silent_frame(size=3840):
    return np.zeros(size // 2, dtype=np.int16).tobytes()

def process_audio(raw_frames):
    if not raw_frames:
        return b""

    active_chat = get_recent_play_room()
    room = get_room(active_chat) if active_chat else None
    if room and room.muted:
        return make_silent_frame(len(raw_frames[0]))

    frame_len = len(raw_frames[0]) // 2
    mixed = np.zeros(frame_len, dtype=np.float32)

    for frame in raw_frames:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        min_len = min(frame_len, len(samples))
        mixed[:min_len] += samples[:min_len]

    # Get levels
    levels = get_audio_levels()
    volume_mult = levels["volume_multiplier"]
    bass_blend = levels["bass_blend"]
    treble_blend = levels["treble_blend"]

    # Bass boost (IIR low-pass)
    if bass_blend > 0:
        lp_alpha = 0.85
        lp_filtered = np.zeros_like(mixed)
        prev_lp = 0.0
        for i in range(len(mixed)):
            lp_filtered[i] = lp_alpha * prev_lp + (1.0 - lp_alpha) * mixed[i]
            prev_lp = lp_filtered[i]
        mixed = mixed + bass_blend * lp_filtered

    # Treble boost (IIR high-pass)
    if treble_blend > 0:
        hp_alpha = 0.9
        hp_filtered = np.zeros_like(mixed)
        prev_in = 0.0
        prev_out = 0.0
        for i in range(len(mixed)):
            curr = mixed[i]
            hp_filtered[i] = hp_alpha * (prev_out + curr - prev_in)
            prev_in = curr
            prev_out = hp_filtered[i]
        mixed = mixed + treble_blend * hp_filtered

    # Voice loudness: controlled gain + per-frame leveling + soft limiter.
    # The previous volume multipliers (30x, 300x, 1500x...) drove tanh
    # straight into saturation, which made the voice harsh rather than clearer.
    rms = float(np.sqrt(np.mean(mixed * mixed))) if mixed.size else 0.0
    agc_gain = min(3.0, 8000.0 / max(rms, 2000.0))

    # Keep the existing volume-level control, but make its scale practical.
    level_gain = float(np.sqrt(max(volume_mult, 1.0) / 30.0))
    level_gain = min(3.0, max(0.75, level_gain))

    voice_gain = 2.0 * agc_gain * level_gain
    boosted = (mixed / 32768.0) * voice_gain
    mixed = np.tanh(boosted) * 32767.0

    mixed = np.clip(mixed, -32767, 32767)
    return mixed.astype(np.int16).tobytes()
