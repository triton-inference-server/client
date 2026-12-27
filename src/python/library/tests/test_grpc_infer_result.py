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

import importlib.util
import pathlib
import sys
import unittest
from types import SimpleNamespace

from google.protobuf import descriptor_pb2

_LIBRARY_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_LIBRARY_DIR) not in sys.path:
    sys.path.insert(0, str(_LIBRARY_DIR))

_INFER_RESULT_PATH = _LIBRARY_DIR / "tritonclient" / "grpc" / "_infer_result.py"
_SPEC = importlib.util.spec_from_file_location("_grpc_infer_result", _INFER_RESULT_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
InferResult = _MODULE.InferResult


class TestGrpcInferResult(unittest.TestCase):
    def setUp(self):
        self.output0 = descriptor_pb2.FieldDescriptorProto(
            name="output0", number=1, type_name="FP32"
        )
        self.output1 = descriptor_pb2.FieldDescriptorProto(
            name="output1", number=2, type_name="INT32"
        )
        self.response = SimpleNamespace(outputs=[self.output0, self.output1])
        self.infer_result = InferResult(self.response)

    def test_get_output_as_json(self):
        result = self.infer_result.get_output("output0", as_json=True)
        self.assertEqual(
            result,
            {"name": "output0", "number": 1, "type_name": "FP32"},
        )

    def test_get_output_as_proto_default(self):
        result = self.infer_result.get_output("output1")
        self.assertIs(result, self.output1)

    def test_get_output_missing_returns_none(self):
        self.assertIsNone(self.infer_result.get_output("missing", as_json=False))
        self.assertIsNone(self.infer_result.get_output("missing", as_json=True))

    def test_get_output_empty_outputs_returns_none(self):
        empty_result = InferResult(SimpleNamespace(outputs=[]))
        self.assertIsNone(empty_result.get_output("output0", as_json=True))
        self.assertIsNone(empty_result.get_output("output0", as_json=False))


if __name__ == "__main__":
    unittest.main()
