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

"""Decode JPEGs of each chroma subsampling to RGB and planar RGB and compare the pixels with Pillow's decode.

Also covers the image properties, decoding from bytes, arrays and paths, batches of mixed subsamplings, the fallback
to RGB for unsupported output formats, HIP device selection and invalid input. Requires NumPy and Pillow.
"""
import argparse
import io
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as error:
    print(f"Skipping jpeg_format_test: {error}")
    sys.exit(77)
import rocpyjpegdecode.jpegTypes as jt
import pyRocJpegDecode.decoder as jdec

RGB, RGB_PLANAR = jt.ROCJPEG_OUTPUT_RGB, jt.ROCJPEG_OUTPUT_RGB_PLANAR
ROCM_DEVICE = 10  # DLPack kDLROCM


def fixtures(media_dir):
    """Generated 4:4:4, 4:2:2, 4:2:0 and 4:0:0 JPEGs, plus the installed rocJPEG images (4:4:0 where shipped)."""
    height, width = 96, 128
    rgb = np.empty((height, width, 3), np.uint8)
    rgb[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    rgb[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    rgb[..., 2] = 96
    images = {}
    for name, subsampling in (("444", 0), ("422", 1), ("420", 2)):
        data = io.BytesIO()
        Image.fromarray(rgb).save(data, "JPEG", subsampling=subsampling, quality=95)
        images[f"generated_{name}"] = data.getvalue()
    data = io.BytesIO()
    Image.fromarray(rgb[..., 1]).save(data, "JPEG", quality=95)
    images["generated_400"] = data.getvalue()
    if media_dir:
        for path in sorted(Path(media_dir).glob("*.jpg")):
            images[path.name] = path.read_bytes()
    return images


def pillow_rgb(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def assert_close(actual, expected, label):
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    error = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    # Hardware and libjpeg-turbo use different IDCT and chroma upsampling.
    assert error.mean() < 3 and np.percentile(error, 99) < 24, (label, error.mean(), error.max())


def decoded_rgb(image, output_format):
    """Check the layout of one decoded image and return its pixels as an HxWx3 host array."""
    height, width = image.height, image.width
    assert image.__dlpack_device__()[0] == ROCM_DEVICE
    assert image.dtype == "|u1"
    if output_format == RGB:
        assert tuple(image.shape) == (height, width, 3) and tuple(image.ext_buf[0].shape) == (height, width, 3)
        assert tuple(image.strides)[1:] == (3, 1)
        try:
            image.to_numpy(3)
        except IndexError:
            pass
        else:
            raise AssertionError("to_numpy accepted a plane index beyond the image planes")
        return image.to_numpy()
    for plane in range(3):
        assert tuple(image.ext_buf[plane].shape) == (height, width)
    assert tuple(image.shapeY) == tuple(image.shapeU) == tuple(image.shapeV) == tuple(image.shapeUV) == (height, width)
    return np.stack([image.to_numpy(plane) for plane in range(3)], axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--media-dir", type=Path)
    args = parser.parse_args()

    num_devices, ready = jdec.initialize_hip(0, True)
    if not ready:
        print("Skipping jpeg_format_test: no GPU")
        sys.exit(77)
    assert jdec.initialize_hip(-1, False) == (num_devices, True)
    assert jdec.initialize_hip(num_devices, False) == (num_devices, False)

    images = fixtures(args.media_dir)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, data in images.items():
            paths.append(str(Path(tmp, name if name.endswith(".jpg") else name + ".jpg")))
            Path(paths[-1]).write_bytes(data)
        references = {name: pillow_rgb(data) for name, data in images.items()}

        for output_format in (RGB, RGB_PLANAR):
            decoder = jdec.decoder(output_format=output_format)
            for (name, data), path in zip(images.items(), paths):
                for source in (data, np.frombuffer(data, dtype=np.uint8), path):
                    _, image = decoder.decode(source)
                    pixels = decoded_rgb(image, output_format)
                    if name.startswith("generated_"):
                        assert_close(pixels, references[name], (name, output_format))
                _, image = decoder.read(path)
                assert (image.width, image.height) == references[name].shape[1::-1]
            names, encoded = list(images), list(images.values())
            # rocJPEG rejects batches of more than six images on GPUs with one JPEG engine, such as Navi 48.
            for start in range(0, len(names), 4):
                chunk = range(start, min(start + 4, len(names)))
                for _, batch in (decoder.decode([encoded[i] for i in chunk]), decoder.read([paths[i] for i in chunk])):
                    assert len(batch) == len(chunk)
                    for image, i in zip(batch, chunk):
                        pixels = decoded_rgb(image, output_format)
                        if names[i].startswith("generated_"):
                            assert_close(pixels, references[names[i]], (names[i], "batch", output_format))

        # One decoder can switch layouts between images.
        decoder = jdec.decoder()
        for output_format in (RGB_PLANAR, RGB):
            decoder.set_output_image_format(output_format)
            decoded_rgb(decoder.decode(images["generated_420"])[1], output_format)

        # rocPyDecode decodes JPEG to RGB layouts only; other formats fall back to RGB.
        expected = jdec.decoder(output_format=RGB).decode(images["generated_420"])[1].to_numpy()
        for output_format in (jt.ROCJPEG_OUTPUT_NATIVE, jt.ROCJPEG_OUTPUT_YUV_PLANAR, jt.ROCJPEG_OUTPUT_Y,
                              jt.ROCJPEG_OUTPUT_FORMAT_MAX):
            _, image = jdec.decoder(output_format=output_format).decode(images["generated_420"])
            assert np.array_equal(decoded_rgb(image, RGB), expected), output_format

        # Invalid input is reported on stderr and yields an image without pixels.
        missing = str(Path(tmp, "missing.jpg"))
        for label, source in (("garbage", b"not a jpeg"), ("truncated", images["generated_420"][:200]),
                              ("missing file", missing)):
            _, image = jdec.decoder().decode(source)
            assert tuple(image.ext_buf[0].shape) == (), label
            try:
                image.to_numpy()
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"to_numpy returned pixels for {label}")
    print(f"Decoded {len(images)} JPEGs to RGB and planar RGB: {', '.join(images)}")


if __name__ == "__main__":
    main()
