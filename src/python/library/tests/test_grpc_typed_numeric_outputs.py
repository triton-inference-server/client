# SPDX-License-Identifier: BSD-3-Clause

import unittest

import numpy as np
from tritonclient.grpc import InferResult, service_pb2


class TestGrpcInferResult(unittest.TestCase):
    def test_typed_numeric_contents(self):
        # Narrow integers share 32-bit protobuf fields. The array dtype must
        # follow the declared tensor, not the wider representation on the wire.
        cases = (
            ("BOOL", "bool_contents", np.bool_, [False, True]),
            ("INT8", "int_contents", np.int8, [-128, 127]),
            ("INT16", "int_contents", np.int16, [-32768, 32767]),
            ("INT32", "int_contents", np.int32, [-(2**31), 2**31 - 1]),
            ("INT64", "int64_contents", np.int64, [-(2**63), 2**63 - 1]),
            ("UINT8", "uint_contents", np.uint8, [0, 255]),
            ("UINT16", "uint_contents", np.uint16, [0, 65535]),
            ("UINT32", "uint_contents", np.uint32, [0, 2**32 - 1]),
            ("UINT64", "uint64_contents", np.uint64, [0, 2**64 - 1]),
            ("FP32", "fp32_contents", np.float32, [-0.25, 1.5]),
            ("FP64", "fp64_contents", np.float64, [-0.25, 1.5]),
        )
        response = service_pb2.ModelInferResponse()
        for datatype, field, _, values in cases:
            output = response.outputs.add(
                name=datatype, datatype=datatype, shape=[1, 2]
            )
            getattr(output.contents, field).extend(values)
        result = InferResult(response)
        for datatype, _, dtype, values in cases:
            with self.subTest(datatype=datatype):
                actual = result.as_numpy(datatype)
                self.assertEqual(actual.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(actual, np.array([values], dtype=dtype))

    def test_scalar_and_empty_typed_outputs(self):
        response = service_pb2.ModelInferResponse()
        scalar = response.outputs.add(name="scalar", datatype="BOOL")
        scalar.contents.bool_contents.append(False)
        response.outputs.add(name="empty", datatype="INT16", shape=[2, 0])
        result = InferResult(response)
        scalar_array = result.as_numpy("scalar")
        self.assertEqual(scalar_array.shape, ())
        self.assertEqual(scalar_array.dtype, np.dtype(np.bool_))
        self.assertFalse(scalar_array.item())
        actual = result.as_numpy("empty")
        self.assertEqual(actual.shape, (2, 0))
        self.assertEqual(actual.dtype, np.dtype(np.int16))
