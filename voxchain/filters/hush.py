"""A filter that keeps only the main speaker with Hush, an open-source speech enhancement model."""

import ctypes
import hashlib
import logging
import platform
import urllib.request
import weakref
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

HUSH_REPO = "weya-ai/hush"
HUSH_FILENAME = "onnx/advanced_dfnet16k_model_best_onnx.tar.gz"
HUSH_REVISION = "a55d932cbf6344d284ac985f21e7f6e5bc4d38a5"  # A pinned model cannot change without a voxchain release
FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)
# The weya_nc libraries that the Hush libraries workflow built from the Hush source. A release cannot change them.
HUSH_LIBRARY_URL = "https://github.com/sachanayush47/voxchain/releases/download/hush-libs-1/"
# The library for each platform (platform.system(), platform.machine()), with its SHA-256 hash.
HUSH_LIBRARIES = {
    ("Darwin", "arm64"): (
        "libweya_nc-macos-arm64.dylib",
        "0f2beea7f667c3588d8125a15ee92cd0127f36de3c4c9a0ec841ea6c6dae0fd3",
    ),
    ("Darwin", "x86_64"): (
        "libweya_nc-macos-x86_64.dylib",
        "500aac10218526e47b3c6a7ac9f501c9076a8580580191b893a2f3624d22ef96",
    ),
    ("Linux", "x86_64"): (
        "libweya_nc-linux-x86_64.so",
        "e8a65f97c158de19f9e18ec511a5c5effbe1a66cc63be6b978c2610aa0403c12",
    ),
    ("Linux", "aarch64"): (
        "libweya_nc-linux-aarch64.so",
        "a5d1ba47d2b0a45b3d54f805ebd5aee559bbb48fbb14bda9549437da0a33bb30",
    ),
    ("Windows", "AMD64"): (
        "weya_nc-windows-x86_64.dll",
        "4317109aea8f280550081668f3657375a54cdb94f52b936b0ccd15e7cba17819",
    ),
}
HUSH_CACHE = Path.home() / ".cache" / "voxchain" / "hush"
# The model weighs approximately 8 MB, so all the filters with the same library and model share one copy.
LOADED_MODELS: dict[tuple[str, str], tuple[object, int]] = {}


def download(url: str) -> bytes:
    """Return the content at ``url``."""
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def prebuilt_library(
    *,
    cache: Path = HUSH_CACHE,
    libraries: dict[tuple[str, str], tuple[str, str]] = HUSH_LIBRARIES,
    system: str | None = None,
    machine: str | None = None,
    fetch: Callable[[str], bytes] = download,
) -> str:
    """Return the path of the prebuilt ``weya_nc`` library for this platform.

    The first call downloads the library from the voxchain release and keeps it in
    ``cache``. Each call checks the library against its pinned hash.
    """
    key = (system or platform.system(), machine or platform.machine())
    if key not in libraries:
        raise RuntimeError(
            f"Hush has no prebuilt library for {key[0]} {key[1]}. Build weya_nc from "
            "https://github.com/pulp-vision/Hush/tree/main/native/weya_nc_build and give its path as library_path"
        )
    name, expected = libraries[key]
    path = cache / expected[:12] / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return str(path)
    logger.info(f"Hush: Download of the library {name}")
    data = fetch(HUSH_LIBRARY_URL + name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"Hush: The downloaded {name} does not match its pinned hash")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{name}.part")  # A download that stops never leaves a half file at the real path
    partial.write_bytes(data)
    partial.replace(path)
    return str(path)


def declare_api(lib) -> None:
    """Declare the C signatures of the ``weya_nc`` functions that :class:`HushFilter` calls."""
    lib.weya_nc_model_load_from_path.argtypes = [ctypes.c_char_p]
    lib.weya_nc_model_load_from_path.restype = ctypes.c_void_p
    lib.weya_nc_session_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float]
    lib.weya_nc_session_create.restype = ctypes.c_void_p
    lib.weya_nc_session_free.argtypes = [ctypes.c_void_p]
    lib.weya_nc_session_free.restype = None
    lib.weya_nc_get_frame_length.argtypes = [ctypes.c_void_p]
    lib.weya_nc_get_frame_length.restype = ctypes.c_size_t
    lib.weya_nc_process_frame.argtypes = [ctypes.c_void_p, FLOAT_POINTER, FLOAT_POINTER]
    lib.weya_nc_process_frame.restype = ctypes.c_float


class HushFilter:
    """Keeps only the main speaker. It removes background noise and other voices, for example a TV or a far voice.

    `Hush <https://huggingface.co/weya-ai/hush>`_ (Apache 2.0) is a version of
    DeepFilterNet3 that is trained to remove competing speakers. It runs on CPU in
    real time and adds approximately 20 ms of delay. Very loud background voices can
    stay. After it removes a background voice, it can make the next short word of the
    user weaker, so put a :class:`~voxchain.filters.loudness.LoudnessGate` before it.

    It needs the ``hush`` extra (``pip install "voxchain[hush]"``). The first
    time, the filter downloads the native ``weya_nc`` library of the `Hush project
    <https://github.com/pulp-vision/Hush>`_ for macOS, Linux (x86_64 or ARM) or
    Windows (x86_64), and the model from Hugging Face. Both are pinned
    and checked. On another platform, build the library and give its path as
    ``library_path``. To use a local copy of the model, give ``model_path``.
    ``attenuation_limit_db`` is the maximum reduction of the noise. 100 dB removes it.
    """

    def __init__(
        self,
        *,
        library_path: str | None = None,
        model_path: str | None = None,
        sample_rate: int = 16000,
        attenuation_limit_db: float = 100.0,
        load_library: Callable[[str], object] = ctypes.CDLL,
        find_library: Callable[[], str] = prebuilt_library,
    ) -> None:
        try:
            import numpy as np
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError('HushFilter requires the hush extra: pip install "voxchain[hush]"') from e

        self._np = np
        library_path = library_path or find_library()
        path = model_path or hf_hub_download(HUSH_REPO, HUSH_FILENAME, revision=HUSH_REVISION)
        if (library_path, path) not in LOADED_MODELS:
            lib = load_library(library_path)
            declare_api(lib)
            model = lib.weya_nc_model_load_from_path(path.encode())
            if not model:
                raise RuntimeError(f"Hush: The library could not load the model at {path}")
            LOADED_MODELS[library_path, path] = (lib, model)

        self._lib, model = LOADED_MODELS[library_path, path]
        self._session = self._lib.weya_nc_session_create(model, sample_rate, attenuation_limit_db)
        if not self._session:
            raise RuntimeError(f"Hush: The library could not start a session at {sample_rate} Hz")
        weakref.finalize(self, self._lib.weya_nc_session_free, self._session)
        self._frame_bytes = self._lib.weya_nc_get_frame_length(self._session) * 2
        self._output = np.zeros(self._frame_bytes // 2, dtype=np.float32)
        self._pending = b""
        logger.info(f"Hush loaded | sample_rate={sample_rate} | frame={self._frame_bytes // 2} samples")

    def process(self, pcm: bytes) -> bytes:
        """Return the audio of ``pcm`` with only the main speaker. A part of a frame waits for the next chunk."""
        np = self._np
        data = self._pending + pcm
        end = len(data) - len(data) % self._frame_bytes
        self._pending = data[end:]
        out = bytearray()
        for start in range(0, end, self._frame_bytes):
            frame = np.frombuffer(data[start : start + self._frame_bytes], dtype=np.int16).astype(np.float32) / 32768
            self._lib.weya_nc_process_frame(
                self._session, frame.ctypes.data_as(FLOAT_POINTER), self._output.ctypes.data_as(FLOAT_POINTER)
            )
            out += (np.clip(self._output, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return bytes(out)
