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
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import gevent
import numpy as np
import rapidjson as json
import tritonclient.http as httpclient
import tritonclient.http.aio as asynchttpclient
from tritonclient._request import Request
from tritonclient.http.auth import BasicAuth

_RESPONSE = b'{"outputs":[]}'


def _inputs(size=4, binary_data=True):
    infer_input = httpclient.InferInput("input", [size], "FP32")
    infer_input.set_data_from_numpy(
        np.zeros([size], dtype=np.float32), binary_data=binary_data
    )
    return [infer_input]


class RequestHeadersTest(unittest.TestCase):
    def _client(self, **kwargs):
        """A client that stores the requests instead of sending them."""
        self.sent = []

        def post(request_uri, body, headers):
            self.sent.append((body, dict(headers)))
            gevent.sleep(0.05)
            return MagicMock(
                status_code=200,
                get=MagicMock(return_value=None),
                read=MagicMock(return_value=_RESPONSE),
            )

        client = httpclient.InferenceServerClient("localhost:8000", **kwargs)
        client._client_stub.post = post
        self.addCleanup(client.close)
        return client

    def test_infer_keeps_caller_headers(self):
        client = self._client()
        headers = {"key": "value"}

        client.infer(
            "model",
            _inputs(),
            headers=headers,
            request_compression_algorithm="gzip",
            response_compression_algorithm="gzip",
        )
        self.assertEqual(headers, {"key": "value"})

        # The next request must not inherit anything from the previous one.
        client.infer("model", _inputs(binary_data=False), headers=headers)
        self.assertEqual(self.sent[1][1], {"key": "value"})

    def test_async_infer_shared_headers(self):
        # Requests over the greenlet limit are sent after async_infer() returned.
        client = self._client(max_greenlets=1)
        headers = {"key": "value"}

        requests = [
            client.async_infer("model", _inputs(size), headers=headers)
            for size in (9, 10, 100)
        ]
        for request in requests:
            request.get_result()

        self.assertEqual(len(self.sent), 3)
        for (body, sent_headers), size in zip(self.sent, (9, 10, 100)):
            header_length = sent_headers["Inference-Header-Content-Length"]
            self.assertEqual(len(body) - header_length, size * 4)
            json.loads(body[:header_length])
        self.assertEqual(headers, {"key": "value"})

    def test_plugin_keeps_caller_headers(self):
        headers = {"key": "value"}
        request = Request(headers)
        BasicAuth("user", "password")(request)

        self.assertIn("authorization", request.headers)
        self.assertEqual(headers, {"key": "value"})


class AsyncRequestHeadersTest(unittest.IsolatedAsyncioTestCase):
    async def test_infer_keeps_caller_headers(self):
        response = MagicMock(
            status=200, headers={}, read=AsyncMock(return_value=_RESPONSE)
        )
        headers = {"key": "value"}

        async with asynchttpclient.InferenceServerClient("localhost:8000") as client:
            with patch.object(
                client._stub, "post", AsyncMock(return_value=response)
            ) as post:
                await client.infer(
                    "model",
                    _inputs(),
                    headers=headers,
                    request_compression_algorithm="gzip",
                    response_compression_algorithm="gzip",
                )
                self.assertEqual(headers, {"key": "value"})

                await client.infer("model", _inputs(binary_data=False), headers=headers)
                self.assertEqual(post.call_args.kwargs["headers"], {"key": "value"})


if __name__ == "__main__":
    unittest.main()
