# Copyright 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import multiprocessing
import os
import subprocess
import sys
import threading
import unittest
from contextlib import contextmanager
from multiprocessing import resource_tracker, shared_memory
from unittest.mock import patch

import numpy
import tritonclient.utils as utils
import tritonclient.utils.shared_memory as shm


class SharedMemoryTest(unittest.TestCase):
    """
    Testing shared memory utilities
    """

    def setUp(self):
        self.shm_handles = []

    def tearDown(self):
        for shm_handle in self.shm_handles:
            shm.destroy_shared_memory_region(shm_handle)

    def test_lifecycle(self):
        cpu_tensor = numpy.ones([4, 4], dtype=numpy.float32)
        byte_size = 64
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", byte_size)
        )

        self.assertEqual(len(shm.mapped_shared_memory_regions()), 1)

        # Set data from Numpy array
        shm.set_shared_memory_region(self.shm_handles[0], [cpu_tensor])
        shm_tensor = shm.get_contents_as_numpy(
            self.shm_handles[0], numpy.float32, [4, 4]
        )

        self.assertTrue(numpy.allclose(cpu_tensor, shm_tensor))

        shm.destroy_shared_memory_region(self.shm_handles.pop(0))

    def test_invalid_create_shm(self):
        # Raises error since tried to create invalid system shared memory region
        with self.assertRaisesRegex(
            shm.SharedMemoryException, "unable to create the shared memory region"
        ):
            self.shm_handles.append(
                shm.create_shared_memory_region("dummy_data", "/dummy_data", -1)
            )

    def test_set_region_scalar(self):
        scalar = numpy.array(42, dtype=numpy.int32)
        handle = shm.create_shared_memory_region("shm_name", "shm_key", scalar.nbytes)
        self.shm_handles.append(handle)

        shm.set_shared_memory_region(handle, [scalar])
        result = shm.get_contents_as_numpy(handle, scalar.dtype, scalar.shape)

        self.assertEqual(result.shape, ())
        self.assertEqual(result.item(), scalar.item())

    def test_set_region_offset(self):
        large_tensor = numpy.ones([4, 4], dtype=numpy.float32)
        large_size = 64
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", large_size)
        )
        shm.set_shared_memory_region(self.shm_handles[0], [large_tensor])
        small_tensor = numpy.zeros([2, 4], dtype=numpy.float32)
        small_size = 32
        shm.set_shared_memory_region(
            self.shm_handles[0], [small_tensor], offset=large_size - small_size
        )
        shm_tensor = shm.get_contents_as_numpy(
            self.shm_handles[0], numpy.float32, [2, 4], offset=large_size - small_size
        )

        self.assertTrue(numpy.allclose(small_tensor, shm_tensor))

    def test_set_region_oversize(self):
        large_tensor = numpy.ones([4, 4], dtype=numpy.float32)
        small_size = 32
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", small_size)
        )
        with self.assertRaisesRegex(
            shm.SharedMemoryException, "unable to set the shared memory region"
        ):
            shm.set_shared_memory_region(self.shm_handles[0], [large_tensor])

    def test_duplicate_key(self):
        # by default, return the same handle if existed, warning will be print
        # if size is different
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", 32)
        )
        with self.assertRaisesRegex(
            shm.SharedMemoryException,
            "unable to create the shared memory region",
        ):
            self.shm_handles.append(
                shm.create_shared_memory_region(
                    "shm_name", "shm_key", 32, create_only=True
                )
            )

        # Get handle to the same shared memory region but with larger size requested,
        # check if actual size is checked
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", 64)
        )

        self.assertEqual(len(shm.mapped_shared_memory_regions()), 1)

        large_tensor = numpy.ones([4, 4], dtype=numpy.float32)
        with self.assertRaisesRegex(
            shm.SharedMemoryException, "unable to set the shared memory region"
        ):
            shm.set_shared_memory_region(self.shm_handles[-1], [large_tensor])

    def test_destroy_duplicate(self):
        # destruction of duplicate shared memory region will occur when the last
        # managed handle is destroyed
        self.assertEqual(len(shm.mapped_shared_memory_regions()), 0)
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", 64)
        )
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", 32)
        )
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", 32)
        )
        self.assertEqual(len(shm.mapped_shared_memory_regions()), 1)

        shm.destroy_shared_memory_region(self.shm_handles.pop(0))
        shm.destroy_shared_memory_region(self.shm_handles.pop(0))
        self.assertEqual(len(shm.mapped_shared_memory_regions()), 1)

        shm.destroy_shared_memory_region(self.shm_handles.pop(0))
        self.assertEqual(len(shm.mapped_shared_memory_regions()), 0)

    def test_destroy_in_other_process(self):
        # a process that only opened the region should not remove it, neither when
        # it destroys its handle nor when it exits
        cpu_tensor = numpy.arange(16, dtype=numpy.float32)
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", cpu_tensor.nbytes)
        )
        shm.set_shared_memory_region(self.shm_handles[0], [cpu_tensor])

        code = (
            "import tritonclient.utils.shared_memory as shm\n"
            "handle = shm.create_shared_memory_region('shm_name', 'shm_key', 64)\n"
            "shm.destroy_shared_memory_region(handle)\n"
        )
        # capturing the output also waits for the resource tracker of the process
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)

        # would be a new region filled with zeros if the first one was removed
        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", cpu_tensor.nbytes)
        )
        shm_tensor = shm.get_contents_as_numpy(self.shm_handles[1], numpy.float32, [16])
        self.assertTrue(numpy.array_equal(cpu_tensor, shm_tensor))

    @unittest.skipIf(os.name == "nt", "Windows has no resource tracker")
    def test_destroy_recreated_region(self):
        # this process opens a region, which its owner then removes, and creates a
        # new one with the same key. Its last handle belongs to the old region, but
        # the new one still has to be removed from the resource tracker.
        owner = shared_memory.SharedMemory("shm_key", create=True, size=64)
        old_handle = shm.create_shared_memory_region("shm_name", "shm_key", 64)
        owner.close()
        owner.unlink()
        new_handle = shm.create_shared_memory_region("shm_name", "shm_key", 64)

        with patch.object(
            resource_tracker, "unregister", wraps=resource_tracker.unregister
        ) as unregister:
            shm.destroy_shared_memory_region(new_handle)
            shm.destroy_shared_memory_region(old_handle)
        unregister.assert_called_once()

    @staticmethod
    def _open_and_destroy_region():
        shm.destroy_shared_memory_region(
            shm.create_shared_memory_region("shm_name", "shm_key", 64)
        )

    @contextmanager
    def _other_thread_opening_region(self):
        # runs the body of the with statement while another thread is in the middle
        # of opening a region
        owner = shared_memory.SharedMemory("shm_key", create=True, size=64)
        open_region = shared_memory.SharedMemory
        opening = threading.Event()
        body_done = threading.Event()

        def open_slowly(*args, **kwargs):
            if threading.current_thread() is thread:
                opening.set()
                # a fork waits until the region is open, so do not wait for long
                body_done.wait(1)
            return open_region(*args, **kwargs)

        thread = threading.Thread(target=self._open_and_destroy_region)
        try:
            with patch.object(shared_memory, "SharedMemory", open_slowly):
                thread.start()
                self.assertTrue(opening.wait(10))
                yield
                body_done.set()
                thread.join()
        finally:
            owner.close()
            owner.unlink()

    @unittest.skipIf(
        sys.version_info >= (3, 13) or not hasattr(os, "fork"),
        "Only Python versions before 3.13 use a lock, which matters for a fork",
    )
    def test_open_region_after_fork(self):
        # a process forked while another thread opens a region can open regions too
        process = multiprocessing.get_context("fork").Process(
            target=self._open_and_destroy_region
        )
        with self._other_thread_opening_region():
            process.start()
            process.join(10)
        if process.exitcode is None:
            process.kill()
            process.join()
        self.assertEqual(process.exitcode, 0)

    @unittest.skipIf(
        sys.version_info >= (3, 13) or os.name == "nt",
        "Only Python versions before 3.13 replace the registration",
    )
    def test_register_region_of_other_thread(self):
        # regions that other threads create meanwhile are still registered
        with patch.object(
            resource_tracker, "register", wraps=resource_tracker.register
        ) as register:
            with self._other_thread_opening_region():
                register.reset_mock()
                region = shared_memory.SharedMemory(create=True, size=8)
            region.close()
            region.unlink()
        register.assert_called_once_with(region._name, "shared_memory")

    def test_numpy_bytes(self):
        int_tensor = numpy.arange(start=0, stop=16, dtype=numpy.int32)
        bytes_tensor = numpy.array(
            [str(x).encode("utf-8") for x in int_tensor.flatten()], dtype=object
        )
        bytes_tensor = bytes_tensor.reshape(int_tensor.shape)
        bytes_tensor_serialized = utils.serialize_byte_tensor(bytes_tensor)
        byte_size = utils.serialized_byte_size(bytes_tensor_serialized)

        self.shm_handles.append(
            shm.create_shared_memory_region("shm_name", "shm_key", byte_size)
        )

        # Set data from Numpy array
        shm.set_shared_memory_region(self.shm_handles[0], [bytes_tensor_serialized])

        shm_tensor = shm.get_contents_as_numpy(
            self.shm_handles[0],
            numpy.object_,
            [
                16,
            ],
        )

        self.assertTrue(numpy.array_equal(bytes_tensor, shm_tensor))


if __name__ == "__main__":
    unittest.main()
