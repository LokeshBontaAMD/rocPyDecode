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

"""Exercise the Python video helpers without a GPU.

Covers stream_provider, the demuxer's seek, close and error paths, codec name and ID translation, PyAV detection and
pyRocVideoDecode.types. Requires PyAV and NumPy.
"""
import argparse
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pyRocVideoDecode._pyav as pyav
try:
    import numpy as np
    av = pyav.require_av()
except ImportError as error:
    print(f"Skipping video_python_api_test: {error}")
    sys.exit(77)
import rocpydecode
import pyRocVideoDecode.decoder as dec
import pyRocVideoDecode.demuxer as dmx
import pyRocVideoDecode.types as vt


def expect(error_type, function, *args):
    try:
        function(*args)
    except error_type:
        return
    raise AssertionError(f"{function.__name__}{args} did not raise {error_type.__name__}")


def write_audio_only(path):
    with av.open(str(path), "w", format="wav") as out:
        stream = out.add_stream("pcm_s16le", rate=8000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
        frame.sample_rate = 8000
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def write_mpeg4(path):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, 48, "yuv420p"
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 40, np.uint8), format="rgb24")
            for packet in stream.encode(frame.reformat(format="yuv420p")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_stream_provider(path):
    size = Path(path).stat().st_size
    stream = dmx.stream_provider(path)
    assert stream.GetFileStreamProvider() is stream
    assert stream.GetBufferSize() == size
    buffer = bytearray(16)
    assert stream.GetData(buffer, 16) == 16 and bytes(buffer) == Path(path).read_bytes()[:16]
    assert stream.GetBufferSize() == size - 16
    assert stream.GetData(buffer, 0) == 0
    expect(TypeError, stream.GetData, bytes(4), 4)
    stream.close()
    expect(ValueError, stream.GetData, buffer, 4)


def test_demuxer(path):
    for source in (path, Path(path), dmx.stream_provider(path)):
        demuxer = dmx.demuxer(source)
        assert demuxer.vidmux is demuxer
        assert pyav.codec_name(demuxer.GetCodecId()) in ("h264", "hevc", "vp9", "av1")
        assert demuxer.GetBitDepth() == 8
        packets = 0
        while True:
            packet = demuxer.DemuxFrame()
            if packet.end_of_stream:
                break
            assert packet.bitstream_size > 0
            packets += 1
        assert packets > 0
        demuxer.close()

    demuxer = dmx.demuxer(path)
    for frame, mode, criteria in ((-1, 0, 0), (0, 2, 0), (0, 0, 2)):
        expect(ValueError, demuxer.SeekFrame, frame, mode, criteria)
    for frame, mode, criteria in ((0, 0, 0), (10, 0, 0), (10, 1, 0), (Fraction(1, 2), 0, 1), (Fraction(1, 3), 1, 1)):
        packet = demuxer.SeekFrame(frame, mode, criteria)
        assert not packet.end_of_stream and packet.bitstream_size > 0, (frame, mode, criteria)
    assert demuxer.SeekFrame(10 ** 6, 0, 0).end_of_stream
    demuxer.close()
    demuxer.close()
    for method in (demuxer.GetCodecId, demuxer.GetBitDepth, demuxer.DemuxFrame, demuxer.__enter__):
        expect(ValueError, method)
    with dmx.demuxer(path) as context_demuxer:
        assert context_demuxer.GetBitDepth() == 8
    expect(ValueError, context_demuxer.DemuxFrame)


def test_demuxer_errors(tmp):
    audio, mpeg4 = Path(tmp, "audio.wav"), Path(tmp, "mpeg4.mp4")
    write_audio_only(audio)
    write_mpeg4(mpeg4)
    expect(ValueError, dmx.demuxer, audio)
    expect(ValueError, dmx.demuxer, mpeg4)
    expect(FileNotFoundError, dmx.demuxer, Path(tmp, "missing.mp4"))


def test_codecs():
    enum = rocpydecode.decTypes.rocDecVideoCodec
    assert pyav.codec_name(enum.rocDecVideoCodec_HEVC) == "hevc"
    assert pyav.codec_name("H265") == pyav.codec_name("hevc") == "hevc"
    assert pyav.codec_name(225) == "av1"
    for name, suffix in (("h264", "AVC"), ("vp9", "VP9"), ("av1", "AV1"), ("mpeg2", "MPEG2")):
        assert pyav.codec_id(name) == getattr(enum, "rocDecVideoCodec_" + suffix)
    for unsupported in ("theora", 9999, 1.5, None):
        expect(ValueError, pyav.codec_name, unsupported)


def test_require_av():
    saved = sys.modules["av"]
    try:
        sys.modules["av"] = None  # Makes "import av" raise ImportError.
        expect(ImportError, pyav.require_av)
    finally:
        sys.modules["av"] = saved
    version = av.__version__
    try:
        av.__version__ = "18.0.0"
        expect(ImportError, pyav.require_av)
    finally:
        av.__version__ = version
    assert pyav.require_av() is av


def test_types():
    for name, value in vt._known_types.values():
        assert vt.data_type_function(value) == name
    expect(RuntimeError, vt.data_type_function, object())


def test_packets():
    buffer = np.arange(64, dtype=np.uint8)
    packet = dec.GetRocPyDecPacket(0, size=buffer.size, buffer=buffer)
    assert packet.bitstream_size == buffer.size
    expect(ValueError, dec.GetRocPyDecPacket, 0, buffer.size + 1, buffer)
    expect(ValueError, dec.GetRocPyDecPacket, 0, 16, buffer[::2])
    empty = rocpydecode.PyPacketData()
    assert len(empty.ext_buf) == 3 and tuple(empty.shape) == () and tuple(empty.shapeV) == ()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Python video helper tests")
    parser.add_argument("-i", "--input", type=str, required=True, help="8-bit test video")
    args = parser.parse_args()
    if not Path(args.input).is_file():
        print(f"Skipping video_python_api_test: test media unavailable: {args.input}")
        sys.exit(77)
    test_stream_provider(args.input)
    test_demuxer(args.input)
    with tempfile.TemporaryDirectory() as tmp:
        test_demuxer_errors(tmp)
    test_codecs()
    test_require_av()
    test_types()
    test_packets()
    print("Python video helper tests passed.")
