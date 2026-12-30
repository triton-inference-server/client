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
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS' AND ANY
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

import os
import shutil
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from packaging.requirements import Requirement

LIBRARY = Path(__file__).resolve().parents[1] / "library"
CustomMetadataHook = run_path(str(LIBRARY / "hatch_build.py"))["CustomMetadataHook"]


def optional_dependencies(root):
    metadata = {}
    with patch.dict(os.environ, VERSION="0.0.0"):
        CustomMetadataHook(str(root), {}).update(metadata)
    return metadata["optional-dependencies"]


def enabled(requirements, platform):
    result = set()
    for req in map(Requirement, requirements):
        if req.marker is None or req.marker.evaluate({"sys_platform": platform}):
            req.marker = None
            result.add(req)
    return result


class TestOptionalDependencies(unittest.TestCase):
    def test_all_excludes_cuda_only_on_macos(self):
        extras = optional_dependencies(LIBRARY)
        for platform in ("darwin", "linux", "win32"):
            with self.subTest(platform=platform):
                self.assertIn(
                    Requirement("cuda-python"), enabled(extras["cuda"], platform)
                )
                expected = set()
                for name in ("grpc", "http", "perf_analyzer"):
                    expected.update(enabled(extras[name], platform))
                if platform != "darwin":
                    expected.update(enabled(extras["cuda"], platform))
                self.assertEqual(enabled(extras["all"], platform), expected)

    def test_all_preserves_cuda_requirements_and_markers(self):
        package = "example[fast]>=1,<5"
        marked = f'{package}; sys_platform == "darwin" or sys_platform == "linux"'
        direct = "other @ https://example.org/pkg.zip#subdirectory=python"
        with TemporaryDirectory() as root:
            path = Path(root) / "requirements"
            shutil.copytree(LIBRARY / "requirements", path)
            (path / "requirements_cuda.txt").write_text(
                f"# CUDA dependencies\n\n{marked}  # note\n{direct}\n"
            )
            extras = optional_dependencies(root)

        self.assertCountEqual(
            list(map(Requirement, extras["cuda"])),
            [Requirement(marked), Requirement(direct)],
        )
        for platform in ("darwin", "linux", "win32"):
            with self.subTest(platform=platform):
                active = enabled(extras["all"], platform)
                self.assertEqual(Requirement(package) in active, platform == "linux")
                self.assertEqual(Requirement(direct) in active, platform != "darwin")
