"""G.711 mu-law, the 8-bit audio of phone calls, to and from PCM16. Python 3.13 removed ``audioop``, which did this."""

import array
import sys

BIAS = 0x84  # The G.711 bias, which makes the curve start at a small value, not at zero
CLIP = 32635  # The largest value that the encoding keeps. Louder samples clip to it


def decode_sample(byte: int) -> int:
    """Return the PCM16 value of one mu-law byte."""
    byte = ~byte & 0xFF
    magnitude = (((byte & 0x0F) << 3) + BIAS) << ((byte >> 4) & 0x07)
    return BIAS - magnitude if byte & 0x80 else magnitude - BIAS


def encode_sample(sample: int) -> int:
    """Return the mu-law byte of one PCM16 value."""
    sign = 0x80 if sample < 0 else 0
    magnitude = min(abs(sample), CLIP) + BIAS
    exponent = max(0, magnitude.bit_length() - 8)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return ~(sign | (exponent << 4) | mantissa) & 0xFF


DECODE = array.array("h", [decode_sample(byte) for byte in range(256)])
ENCODE = bytes(encode_sample(value - 65536 if value > 32767 else value) for value in range(65536))


def ulaw_to_pcm16(data: bytes) -> bytes:
    """Decode mu-law bytes to little-endian PCM16 at the same sample rate."""
    samples = array.array("h", (DECODE[byte] for byte in data))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def pcm16_to_ulaw(data: bytes) -> bytes:
    """Encode little-endian PCM16 to mu-law bytes at the same sample rate."""
    samples = array.array("h", data[: len(data) - len(data) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    return bytes(ENCODE[sample & 0xFFFF] for sample in samples)
