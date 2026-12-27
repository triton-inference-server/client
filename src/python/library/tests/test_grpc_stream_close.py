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

import threading
import time
import unittest
from concurrent import futures

import grpc
import numpy as np
import tritonclient.grpc as grpcclient
from tritonclient.grpc import service_pb2, service_pb2_grpc


class _EchoService(service_pb2_grpc.GRPCInferenceServiceServicer):
    def ModelStreamInfer(self, request_iterator, context):
        for request in request_iterator:
            yield service_pb2.ModelStreamInferResponse(
                infer_response=service_pb2.ModelInferResponse(id=request.id)
            )


def _request_consumer_threads():
    # gRPC runs the request iterator of a stream on its own thread.
    return [
        t
        for t in threading.enumerate()
        if t is not threading.main_thread()
        and t.name.startswith("Thread-")
        and "(_run)" in t.name
    ]


class TestStreamClose(unittest.TestCase):
    def setUp(self):
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(
            _EchoService(), self._server
        )
        port = self._server.add_insecure_port("127.0.0.1:0")
        self._server.start()
        self._client = grpcclient.InferenceServerClient(f"127.0.0.1:{port}")

    def tearDown(self):
        self._client.close()
        self._server.stop(0)

    def _run_stream(self, cancel_requests):
        received = threading.Event()
        self._client.start_stream(callback=lambda result, error: received.set())
        data = grpcclient.InferInput("INPUT", [1], "FP32")
        data.set_data_from_numpy(np.zeros(1, dtype=np.float32))
        self._client.async_stream_infer("model", [data], request_id="1")
        self.assertTrue(received.wait(10))
        # Guard against the helper silently matching nothing.
        self.assertGreater(len(_request_consumer_threads()), 0)
        self._client.stop_stream(cancel_requests=cancel_requests)

    def test_stop_stream_releases_request_thread(self):
        for cancel_requests in (False, True):
            with self.subTest(cancel_requests=cancel_requests):
                before = len(_request_consumer_threads())
                for _ in range(3):
                    self._run_stream(cancel_requests)
                deadline = time.monotonic() + 5
                while (
                    len(_request_consumer_threads()) > before
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                self.assertEqual(len(_request_consumer_threads()), before)


if __name__ == "__main__":
    unittest.main()
