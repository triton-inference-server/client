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
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import unittest
from importlib.util import find_spec


class SharedMemoryOffsetTest(unittest.TestCase):
    def check_reset(self, client, parameters):
        tensors = (
            client.InferInput("X", [1], "INT32"),
            client.InferRequestedOutput("Y"),
        )
        for tensor in tensors:
            for reset in ({}, {"offset": 0}):
                with self.subTest(tensor=type(tensor).__name__, reset=reset):
                    tensor.set_shared_memory("first", 4, offset=16)
                    self.assertIn(
                        "shared_memory_offset", parameters(tensor._get_tensor())
                    )
                    tensor.set_shared_memory("second", 4, **reset)
                    self.assertNotIn(
                        "shared_memory_offset", parameters(tensor._get_tensor())
                    )

    @unittest.skipUnless(find_spec("geventhttpclient"), "requires HTTP support")
    def test_http(self):
        import tritonclient.http as client

        self.check_reset(client, lambda tensor: tensor["parameters"])

    @unittest.skipUnless(find_spec("grpc"), "requires gRPC support")
    def test_grpc(self):
        import tritonclient.grpc as client

        self.check_reset(client, lambda tensor: tensor.parameters)
