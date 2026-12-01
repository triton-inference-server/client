#!/usr/bin/env python3

# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import unittest

import numpy as np
from tritonclient.http import InferInput
from tritonclient.utils import deserialize_bytes_tensor, serialize_byte_tensor


class TestInferInput(unittest.TestCase):
    def test_numpy_bytes_in_object_array_preserves_binary_data(self):
        tensor = np.array([np.bytes_(b"alpha")], dtype=object)
        serialized = serialize_byte_tensor(tensor).item()

        self.assertEqual(serialized, b"\x05\x00\x00\x00alpha")
        np.testing.assert_array_equal(
            deserialize_bytes_tensor(serialized), np.array([b"alpha"], dtype=object)
        )

    def test_http_numpy_bytes_in_object_array_preserves_json_data(self):
        tensor = np.array([np.bytes_(b"alpha")], dtype=object)
        input_tensor = InferInput("INPUT0", [1], "BYTES")

        input_tensor.set_data_from_numpy(tensor, binary_data=False)

        self.assertEqual(input_tensor._get_tensor()["data"], ["alpha"])

    def test_http_numpy_bytes_in_object_array_preserves_binary_data(self):
        tensor = np.array([np.bytes_(b"alpha")], dtype=object)
        input_tensor = InferInput("INPUT0", [1], "BYTES")

        input_tensor.set_data_from_numpy(tensor)

        self.assertEqual(input_tensor._get_binary_data(), b"\x05\x00\x00\x00alpha")


if __name__ == "__main__":
    unittest.main()
