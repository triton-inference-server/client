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
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


import unittest
from unittest.mock import patch

from tritonclient.grpc.aio import InferenceServerClient


class TestGrpcAioClient(unittest.IsolatedAsyncioTestCase):
    async def test_stream_infer_preserves_request_dict(self):
        request = {"model_name": "m", "inputs": []}
        explicit = dict(request, request_id="r", model_version="2")
        original = request.copy()
        original_explicit = explicit.copy()

        async def requests():
            yield request
            yield explicit
            yield request

        async with InferenceServerClient("localhost:8001") as client:
            with patch.object(client._client_stub, "ModelStreamInfer") as stream:
                client.stream_infer(requests())
                messages = [item async for item in stream.call_args.args[0]]

        self.assertEqual(request, original)
        self.assertEqual(explicit, original_explicit)
        self.assertEqual(
            [(msg.model_name, msg.id, msg.model_version) for msg in messages],
            [("m", "", ""), ("m", "r", "2"), ("m", "", "")],
        )


if __name__ == "__main__":
    unittest.main()
