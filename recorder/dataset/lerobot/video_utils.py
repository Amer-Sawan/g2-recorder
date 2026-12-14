"""Video encoding utilities — vendored from LeRobot, torch stripped.

Only the write-path functions are included: encode_video_frames, concatenate_video_files,
get_video_info, get_video_duration_in_s, resolve_vcodec.

Read-path (decode_video_frames, StreamingVideoEncoder, VideoDecoderCache) is excluded.

Copyright 2024 The HuggingFace Inc. team. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import concurrent.futures
import glob
import logging
import multiprocessing
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from functools import cache
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

import av
import pyarrow as pa
from datasets.features.features import register_feature
from PIL import Image

# g2-recorder modification: the depth codec is depth *policy* and lives with the feature
# registration. Imported here (not the other way round) to avoid a circular import
# via this package's __init__ -> lerobot_dataset -> features.
from recorder.dataset.features import DEPTH_VIDEO_CODEC

# Hardware encoders to probe for auto-selection
HW_ENCODERS = [
    "h264_videotoolbox",  # macOS
    "hevc_videotoolbox",  # macOS
    "h264_nvenc",  # NVIDIA GPU
    "hevc_nvenc",  # NVIDIA GPU
    "h264_vaapi",  # Linux Intel/AMD
    "h264_qsv",  # Intel Quick Sync
]

VALID_VIDEO_CODECS = {
    "h264",
    "hevc",
    "libsvtav1",
    "png",  # lossless 16-bit, for metric depth — see recorder.models
    # ffv1 is also lossless and 16-bit-capable, but MP4 refuses it, so it only
    # works with a non-MP4 container. Kept listed for reference; the writers emit
    # .mp4, so depth uses "png" instead.
    "ffv1",
    "auto",
} | set(HW_ENCODERS)

# Pixel format for 16-bit single-channel (depth) sources. The colour default,
# yuv420p, is 8-bit and chroma-subsampled: it would quantise 16-bit millimetre
# depth to 256 levels and destroy the values we recorded.
DEPTH_PIX_FMT = "gray16be"


def _get_codec_options(
    vcodec: str,
    g: int | None = 2,
    crf: int | None = 30,
    preset: int | None = None,
) -> dict:
    """Build codec-specific options dict for video encoding."""
    options = {}

    if g is not None and (
        vcodec in ("h264_videotoolbox", "hevc_videotoolbox") or vcodec not in HW_ENCODERS
    ):
        options["g"] = str(g)

    if crf is not None:
        if vcodec in ("h264", "hevc", "libsvtav1"):
            options["crf"] = str(crf)
        elif vcodec in ("h264_videotoolbox", "hevc_videotoolbox"):
            quality = max(1, min(100, int(100 - crf * 2)))
            options["q:v"] = str(quality)
        elif vcodec in ("h264_nvenc", "hevc_nvenc"):
            options["rc"] = "constqp"
            options["qp"] = str(crf)
        elif vcodec in ("h264_vaapi",):
            options["qp"] = str(crf)
        elif vcodec in ("h264_qsv",):
            options["global_quality"] = str(crf)

    if vcodec == "libsvtav1":
        options["preset"] = str(preset) if preset is not None else "12"

    return options


@cache
def detect_available_hw_encoders() -> list[str]:
    """Probe PyAV/FFmpeg for hardware video encoders that can actually be opened.

    Checking that the codec is compiled in is not enough: an FFmpeg build with
    NVENC support on a host without an NVIDIA GPU/driver (e.g. a CI runner)
    lists ``h264_nvenc`` but ``avcodec_open2`` fails with EPERM at encode time.
    So open a small encoder context (NVENC rejects tiny frames, hence 256x256)
    and treat any failure as "not available". Cached per process: the probe
    opens a real GPU encoder and the answer does not change at runtime.

    The probe runs in a forked child. Opening NVENC here would initialise CUDA
    in this process, and the encode workers forked from it later then fail
    ``cuInit`` with CUDA_ERROR_NOT_INITIALIZED (measured on the Thor).
    """
    ctx = multiprocessing.get_context("fork")
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            return pool.submit(_probe_hw_encoders).result(timeout=60)
    except Exception:
        logging.warning("hardware encoder probe failed; using software encoding", exc_info=True)
        return []


def _probe_hw_encoders() -> list[str]:
    available = []
    for codec_name in HW_ENCODERS:
        try:
            ctx = av.codec.CodecContext.create(codec_name, "w")
            ctx.width = 256
            ctx.height = 256
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, 30)
            ctx.open()
            available.append(codec_name)
        except Exception:
            pass
    return available


def resolve_vcodec(vcodec: str) -> str:
    """Validate vcodec and resolve 'auto' to best available HW encoder, fallback to libsvtav1."""
    if vcodec not in VALID_VIDEO_CODECS:
        raise ValueError(f"Invalid vcodec '{vcodec}'. Must be one of: {sorted(VALID_VIDEO_CODECS)}")
    if vcodec != "auto":
        logging.info(f"Using video codec: {vcodec}")
        return vcodec
    available = detect_available_hw_encoders()
    for encoder in HW_ENCODERS:
        if encoder in available:
            logging.info(f"Auto-selected video codec: {encoder}")
            return encoder
    # Software fallback is H.264, not AV1: training pipelines decode H.264
    # everywhere, and 'auto' silently falling back to libsvtav1 on a host
    # without a HW encoder would write AV1.
    logging.info("No hardware encoder available, falling back to software encoder 'h264'")
    return "h264"


def encode_video_frames(
    imgs_dir: Path | str,
    video_path: Path | str,
    fps: int,
    vcodec: str = "libsvtav1",
    pix_fmt: str = "yuv420p",
    g: int | None = 2,
    crf: int | None = 30,
    fast_decode: int = 0,
    log_level: int | None = av.logging.WARNING,
    overwrite: bool = False,
    preset: int | None = None,
    encoder_threads: int | None = None,
) -> None:
    """Encode PNG frames from a directory into an MP4 video.

    8-bit RGB/JPEG frames take the normal colour path. 16-bit greyscale frames
    (metric depth) are detected from the first frame and forced to a lossless
    codec with a 16-bit pixel format, because the yuv420p/crf=30 colour default
    would quantise them to 8 bits.
    """
    video_path = Path(video_path)
    imgs_dir = Path(imgs_dir)

    # g2-recorder modification: match .png or .jpg (raw passthrough frames) so the
    # encoder reads camera JPEGs directly instead of intermediate PNGs.
    template = "frame-" + ("[0-9]" * 6) + ".*"
    input_list = sorted(
        glob.glob(str(imgs_dir / template)), key=lambda x: int(x.split("-")[-1].split(".")[0])
    )

    if len(input_list) == 0:
        raise FileNotFoundError(f"No images found in {imgs_dir}.")
    with Image.open(input_list[0]) as dummy_image:
        width, height = dummy_image.size
        first_mode = dummy_image.mode

    depth16 = first_mode in ("I;16", "I;16B", "I;16L", "I;16N")
    if depth16:
        # A 16-bit source can only be represented losslessly: override a codec
        # that would quantise it rather than writing a silently degraded file.
        if vcodec != DEPTH_VIDEO_CODEC:
            logging.warning(
                f"16-bit frames in {imgs_dir} need a lossless codec; overriding "
                f"vcodec '{vcodec}' with '{DEPTH_VIDEO_CODEC}'"
            )
        vcodec = DEPTH_VIDEO_CODEC
        pix_fmt = DEPTH_PIX_FMT
    else:
        vcodec = resolve_vcodec(vcodec)

    if video_path.exists() and not overwrite:
        logging.warning(f"Video file already exists: {video_path}. Skipping encoding.")
        return

    video_path.parent.mkdir(parents=True, exist_ok=True)

    if (vcodec == "libsvtav1" or vcodec == "hevc") and pix_fmt == "yuv444p":
        logging.warning(
            f"Incompatible pixel format 'yuv444p' for codec {vcodec}, auto-selecting format 'yuv420p'"
        )
        pix_fmt = "yuv420p"

    video_options = _get_codec_options(vcodec, g, crf, preset)

    if fast_decode:
        key = "svtav1-params" if vcodec == "libsvtav1" else "tune"
        value = f"fast-decode={fast_decode}" if vcodec == "libsvtav1" else "fastdecode"
        video_options[key] = value

    if encoder_threads is not None:
        if vcodec == "libsvtav1":
            lp_param = f"lp={encoder_threads}"
            if "svtav1-params" in video_options:
                video_options["svtav1-params"] += f":{lp_param}"
            else:
                video_options["svtav1-params"] = lp_param
        else:
            video_options["threads"] = str(encoder_threads)

    if log_level is not None:
        logging.getLogger("libav").setLevel(log_level)

    try:
        _write_video(
            video_path, input_list, vcodec, video_options, pix_fmt, fps, width, height, depth16
        )
    except av.error.FFmpegError as error:
        if vcodec not in HW_ENCODERS:
            raise
        # A HW encoder that opened at the startup probe can still refuse later,
        # e.g. while another process holds the GPU (seen on the Thor with the
        # policy server running): fall back to software H.264 for this video.
        logging.warning(f"{vcodec} failed for {video_path} ({error}); re-encoding with 'h264'")
        video_path.unlink(missing_ok=True)
        options = _get_codec_options("h264", g, crf, preset)
        options["preset"] = "veryfast"
        if encoder_threads is not None:
            options["threads"] = str(encoder_threads)
        _write_video(video_path, input_list, "h264", options, pix_fmt, fps, width, height, depth16)

    if log_level is not None:
        av.logging.restore_default_callback()

    if not video_path.exists():
        raise OSError(f"Video encoding did not work. File not found: {video_path}.")


def _write_video(
    video_path: Path,
    input_list: list[str],
    vcodec: str,
    video_options: dict,
    pix_fmt: str,
    fps: int,
    width: int,
    height: int,
    depth16: bool,
) -> None:
    with av.open(str(video_path), "w") as output:
        output_stream = output.add_stream(vcodec, fps, options=video_options)
        output_stream.pix_fmt = pix_fmt
        output_stream.width = width
        output_stream.height = height

        for input_data in input_list:
            with Image.open(input_data) as input_image:
                if depth16:
                    # No RGB conversion: keep the uint16 samples verbatim so
                    # from_ndarray(..., DEPTH_PIX_FMT) carries real millimetres.
                    import numpy as np

                    raw = np.array(input_image, dtype=np.uint16)
                    input_frame = av.VideoFrame.from_ndarray(raw, format=pix_fmt)
                else:
                    input_frame = av.VideoFrame.from_image(input_image.convert("RGB"))
                packet = output_stream.encode(input_frame)
                if packet:
                    output.mux(packet)

        packet = output_stream.encode()
        if packet:
            output.mux(packet)


def concatenate_video_files(
    input_video_paths: list[Path | str], output_video_path: Path, overwrite: bool = True
):
    """Concatenate multiple video files into a single video file using ffmpeg concat demuxer."""
    output_video_path = Path(output_video_path)

    if output_video_path.exists() and not overwrite:
        logging.warning(f"Video file already exists: {output_video_path}. Skipping concatenation.")
        return

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if len(input_video_paths) == 0:
        raise FileNotFoundError("No input video paths provided.")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".ffconcat", delete=False
    ) as tmp_concatenate_file:
        tmp_concatenate_file.write("ffconcat version 1.0\n")
        for input_path in input_video_paths:
            tmp_concatenate_file.write(f"file '{str(Path(input_path).resolve())}'\n")
        tmp_concatenate_file.flush()
        tmp_concatenate_path = tmp_concatenate_file.name

    input_container = av.open(
        tmp_concatenate_path, mode="r", format="concat", options={"safe": "0"}
    )

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_named_file:
        tmp_output_video_path = tmp_named_file.name

    output_container = av.open(tmp_output_video_path, mode="w", options={"movflags": "faststart"})

    stream_map = {}
    for input_stream in input_container.streams:
        if input_stream.type in ("video", "audio", "subtitle"):
            stream_map[input_stream.index] = output_container.add_stream_from_template(
                template=input_stream, opaque=True
            )
            stream_map[input_stream.index].time_base = input_stream.time_base

    for packet in input_container.demux():
        if packet.stream.index not in stream_map:
            continue
        if packet.dts is None:
            continue
        output_stream = stream_map[packet.stream.index]
        packet.stream = output_stream
        output_container.mux(packet)

    input_container.close()
    output_container.close()
    shutil.move(tmp_output_video_path, output_video_path)
    Path(tmp_concatenate_path).unlink()


def get_audio_info(video_path: Path | str) -> dict:
    logging.getLogger("libav").setLevel(av.logging.WARNING)
    audio_info = {}
    with av.open(str(video_path), "r") as audio_file:
        try:
            audio_stream = audio_file.streams.audio[0]
        except IndexError:
            av.logging.restore_default_callback()
            return {"has_audio": False}

        audio_info["audio.channels"] = audio_stream.channels
        audio_info["audio.codec"] = audio_stream.codec.canonical_name
        audio_info["audio.bit_rate"] = audio_stream.bit_rate
        audio_info["audio.sample_rate"] = audio_stream.sample_rate
        audio_info["audio.bit_depth"] = audio_stream.format.bits
        audio_info["audio.channel_layout"] = audio_stream.layout.name
        audio_info["has_audio"] = True

    av.logging.restore_default_callback()
    return audio_info


def get_video_info(video_path: Path | str, is_depth_map: bool | None = None) -> dict:
    logging.getLogger("libav").setLevel(av.logging.WARNING)
    video_info = {}
    with av.open(str(video_path), "r") as video_file:
        try:
            video_stream = video_file.streams.video[0]
        except IndexError:
            av.logging.restore_default_callback()
            return {}

        video_info["video.height"] = video_stream.height
        video_info["video.width"] = video_stream.width
        video_info["video.codec"] = video_stream.codec.canonical_name
        video_info["video.pix_fmt"] = video_stream.pix_fmt
        # g2-recorder modification: 16-bit single-channel sources are metric depth.
        # LeRobot's own writer hardcodes False; detecting it keeps consumers
        # (and training) from treating millimetres as 0-255 intensity.
        if is_depth_map is None:
            is_depth_map = video_stream.pix_fmt in ("gray16le", "gray16be", "gray16", "depth")
        video_info["video.is_depth_map"] = bool(is_depth_map)
        video_info["video.fps"] = int(video_stream.base_rate)
        pixel_channels = get_video_pixel_channels(video_stream.pix_fmt)
        video_info["video.channels"] = pixel_channels

    av.logging.restore_default_callback()
    video_info.update(**get_audio_info(video_path))
    return video_info


def get_video_pixel_channels(pix_fmt: str) -> int:
    if "gray" in pix_fmt or "depth" in pix_fmt or "monochrome" in pix_fmt:
        return 1
    elif "rgba" in pix_fmt or "yuva" in pix_fmt:
        return 4
    elif "rgb" in pix_fmt or "yuv" in pix_fmt:
        return 3
    else:
        raise ValueError("Unknown format")


def get_video_duration_in_s(video_path: Path | str) -> float:
    with av.open(str(video_path)) as container:
        video_stream = container.streams.video[0]
        if video_stream.duration is not None:
            duration = float(video_stream.duration * video_stream.time_base)
        else:
            duration = float(container.duration / av.time_base)
    return duration


@dataclass
class VideoFrame:
    """Provides a type for a dataset containing video frames."""

    pa_type: ClassVar[Any] = pa.struct({"path": pa.string(), "timestamp": pa.float32()})
    _type: str = field(default="VideoFrame", init=False, repr=False)

    def __call__(self):
        return self.pa_type


with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        "'register_feature' is experimental and might be subject to breaking changes in the future.",
        category=UserWarning,
    )
    register_feature(VideoFrame, "VideoFrame")
