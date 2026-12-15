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

"""Check that pyRocJpegDecode.types names every rocJPEG constant correctly; needs no GPU."""
import rocpyjpegdecode.jpegTypes as native
import pyRocJpegDecode.types as types

names = [name for name in dir(native) if name.startswith("ROCJPEG_")]
assert names, "No rocJPEG constants exported"
wrong = {}
for name in names:
    mapped = types.data_type_function(getattr(native, name))
    if mapped != name:
        wrong[name] = mapped
assert not wrong, f"Constants mapped to another name: {wrong}"

for unknown in (object(), "ROCJPEG_CSS_444", None):
    try:
        types.data_type_function(unknown)
    except RuntimeError:
        pass
    else:
        raise AssertionError(f"{unknown!r} was accepted as a rocJPEG constant")
print(f"All {len(names)} rocJPEG constants map to their own names.")
