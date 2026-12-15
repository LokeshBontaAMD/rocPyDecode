# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Decode generated 8- and 10-bit clips with each output memory type and output layout, and a stream that changes
resolution with each reconfigure flush mode.

Clips are encoded at test time with the encoders bundled with PyAV (libx265, SVT-AV1); combinations the encoders or
the GPU do not support are reported and skipped. Requires PyAV, NumPy and a GPU.
"""
import argparse
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    from pyRocVideoDecode._pyav import require_av
    av = require_av()
except ImportError as error:
    print(f"Skipping decoder_formats_test: {error}")
    sys.exit(77)
import pyRocVideoDecode.decoder as dec
import pyRocVideoDecode.demuxer as dmx
import pyRocVideoDecode.types as vt

DLPACK_CPU, DLPACK_ROCM = 1, 10
# Each decoded frame is fetched once, so the actions cycle over the frames of a clip.
DEVICE_ACTIONS = ["yuv", "yuv_planes", "resize", "save_yuv", "save_rgb"] + [f"rgb{f}" for f in range(1, 9)]
HOST_ACTIONS = ["yuv", "yuv_planes", "save_yuv"]


def encode(path, codec, pix_fmt, size, frames, container_format=None):
    width, height = size
    with av.open(str(path), "w", format=container_format) as out:
        stream = out.add_stream(codec, rate=30)
        stream.codec_context.width, stream.codec_context.height = width, height
        stream.codec_context.pix_fmt = pix_fmt
        for i in range(frames):
            image = np.empty((height, width, 3), np.uint8)
            image[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
            image[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
            image[..., 2] = (i * 16) % 256
            frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(format=pix_fmt)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def decoded_frames(decoder, demuxer):
    """Yield once per decoded frame; the caller fetches the frame with one Get* call and releases it."""
    while True:
        packet = demuxer.DemuxFrame()
        for _ in range(decoder.DecodeFrame(packet)):
            yield packet
            decoder.ReleaseFrame(packet)
        if packet.bitstream_size <= 0:
            return


def check_layouts(path, bit_depth, mem_type, tmp):
    demuxer = dmx.demuxer(path)
    codec = dec.GetRocDecCodecID(demuxer.GetCodecId())
    decoder = dec.decoder(codec, mem_type=mem_type)
    if not decoder.IsCodecSupported(0, codec, bit_depth):
        print(f"Codec {codec} at {bit_depth} bits is not supported on this GPU, skipping {path.name}")
        return 0
    host = mem_type == vt.OUT_SURFACE_MEM_HOST_COPIED
    actions = HOST_ACTIONS if host else DEVICE_ACTIONS
    yuv_dtype = "|u1" if bit_depth == 8 else "|u2"
    # A decoder writes every saved frame to the file named in its first SaveFrameToFile call.
    saved = Path(tmp, f"{path.stem}_{mem_type}.out")
    frames = 0
    for index, packet in enumerate(decoded_frames(decoder, demuxer)):
        action = actions[index % len(actions)]
        width, height = decoder.GetWidth(), decoder.GetHeight()
        if action.startswith("rgb"):
            rgb_format = int(action[3:])
            assert decoder.GetFrameRgb(packet, rgb_format) != -1, action
            buffer = packet.ext_buf[0]
            assert buffer.dtype == ("|u2" if rgb_format % 2 == 0 else "|u1"), (action, buffer.dtype)
            assert tuple(buffer.shape) == (height, width, 4 if rgb_format >= 5 else 3), (action, buffer.shape)
        elif action == "save_rgb":
            assert decoder.GetFrameRgb(packet, 1) != -1
            size = saved.stat().st_size if saved.exists() else 0
            decoder.SaveFrameToFile(str(saved), packet.frame_adrs_rgb, decoder.GetOutputSurfaceInfo(),
                                    dec.GetOutputFormat(1))
            assert saved.stat().st_size >= size + width * height * 3
        else:
            assert decoder.GetFrameYuv(packet, action == "yuv_planes") != -1, action
            buffers = [b for b in packet.ext_buf if tuple(b.shape)]
            assert buffers[0].dtype == yuv_dtype, (action, buffers[0].dtype)
            assert buffers[0].__dlpack_device__()[0] == (DLPACK_CPU if host else DLPACK_ROCM)
            if action == "yuv":
                assert tuple(buffers[0].shape) == (height * 3 // 2, width), (action, buffers[0].shape)
                assert tuple(packet.shape) == tuple(buffers[0].shape) and tuple(packet.strides) == tuple(buffers[0].strides)
                assert packet.dtype == yuv_dtype and packet.__dlpack_device__() == buffers[0].__dlpack_device__()
                packet.__dlpack__()
            elif action == "yuv_planes":
                assert [tuple(b.shape)[0] for b in buffers] == [height, height // 2], (action, buffers)
                assert tuple(packet.shapeY) == tuple(buffers[0].shape)
                assert tuple(packet.shapeU) == tuple(packet.shapeUV) == tuple(buffers[1].shape)
                assert tuple(packet.shapeV) == ()  # 4:2:0 surfaces interleave U and V in one plane.
            elif action == "resize":
                assert decoder.ResizeFrame(packet, (width // 2, height // 2), decoder.GetOutputSurfaceInfo())
                assert decoder.GetResizedOutputSurfaceInfo()
            elif action == "save_yuv":
                size = saved.stat().st_size if saved.exists() else 0
                decoder.SaveFrameToFile(str(saved), packet.frame_adrs)
                assert saved.stat().st_size > size
        frames += 1
    assert frames >= len(actions), (path.name, frames)
    return frames


def check_reconfigure(path, tmp):
    for flush_mode in (0, 1, 2):  # none, dump to file, MD5
        demuxer = dmx.demuxer(path)
        decoder = dec.decoder(dec.GetRocDecCodecID(demuxer.GetCodecId()))
        dump = Path(tmp, f"reconfigure_{flush_mode}.yuv")
        decoder.SetReconfigParams(flush_mode, str(dump))
        sizes = set()
        for packet in decoded_frames(decoder, demuxer):
            assert decoder.GetFrameYuv(packet) != -1
            sizes.add((decoder.GetWidth(), decoder.GetHeight()))
        flushed = decoder.GetNumOfFlushedFrames()
        # Frames pending at the resolution change go to the flush callback instead of the caller.
        assert (320, 240) in sizes and ((256, 144) in sizes or flushed > 0), (flush_mode, sizes, flushed)
        if flush_mode == 1 and flushed:
            assert dump.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser(description="rocPyDecode bit depth, memory type and reconfigure tests")
    parser.parse_args()
    clips = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, codec, pix_fmt, bit_depth in (("hevc_8bit.mp4", "libx265", "yuv420p", 8),
                                                ("hevc_10bit.mp4", "libx265", "yuv420p10le", 10),
                                                ("av1_10bit.mp4", "libsvtav1", "yuv420p10le", 10)):
            try:
                encode(Path(tmp, name), codec, pix_fmt, (256, 144), 30)
                clips.append((Path(tmp, name), bit_depth))
            except Exception as error:  # Encoders and pixel formats vary between PyAV builds.
                print(f"Cannot encode {name} with {codec}: {error}")
        if not clips:
            print("Skipping decoder_formats_test: PyAV has no usable HEVC or AV1 encoder")
            sys.exit(77)
        decoded = 0
        for path, bit_depth in clips:
            for mem_type in (vt.OUT_SURFACE_MEM_DEV_INTERNAL, vt.OUT_SURFACE_MEM_DEV_COPIED,
                             vt.OUT_SURFACE_MEM_HOST_COPIED):
                decoded += check_layouts(path, bit_depth, mem_type, tmp)
        if not decoded:
            print("Skipping decoder_formats_test: no generated clip is supported on this GPU")
            sys.exit(77)

        parts = []
        for size in ((256, 144), (320, 240)):
            part = Path(tmp, f"part_{size[0]}x{size[1]}.265")
            encode(part, "libx265", "yuv420p", size, 8, container_format="hevc")
            parts.append(part.read_bytes())
        stream = Path(tmp, "resolution_change.265")
        stream.write_bytes(b"".join(parts))
        check_reconfigure(stream, tmp)
    print(f"Decoded {decoded} frames across {len(clips)} clips and checked reconfiguration.")


if __name__ == "__main__":
    main()
