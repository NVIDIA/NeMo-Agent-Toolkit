# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for how the Piston sandbox reads execution results."""

import json
import subprocess
import sys
from typing import Any
from unittest import mock

import pytest

from nat.tool.code_execution.code_sandbox import PistonSandbox


def _piston_response(stdout: str, stderr: str = "", code: int | None = 0) -> mock.Mock:
    """Build a response shaped like the Piston ``/api/v2/execute`` reply."""
    response = mock.Mock()
    response.json.return_value = {
        "language": "python",
        "version": "3.10.0",
        "run": {
            "stdout": stdout, "stderr": stderr, "code": code, "signal": None, "output": stdout + stderr
        },
    }
    return response


def _wrapper_line(process_status: str, stdout: str, stderr: str) -> str:
    return json.dumps({"process_status": process_status, "stdout": stdout, "stderr": stderr}) + "\n"


@pytest.fixture(name="sandbox")
def sandbox_fixture() -> PistonSandbox:
    return PistonSandbox(uri="http://127.0.0.1:2000/api/v2/")


def test_wrapper_result_is_returned_instead_of_raw_stdout(sandbox: PistonSandbox):
    result = sandbox._parse_request_output(_piston_response(_wrapper_line("completed", "hello\n", "")))

    assert result == {"process_status": "completed", "stdout": "hello\n", "stderr": ""}


def test_error_reported_by_wrapper_is_not_marked_completed(sandbox: PistonSandbox):
    traceback_text = "Traceback (most recent call last):\nZeroDivisionError: division by zero\n"
    result = sandbox._parse_request_output(_piston_response(_wrapper_line("error", "", traceback_text)))

    assert result == {"process_status": "error", "stdout": "", "stderr": traceback_text}


def test_output_outside_the_wrapper_is_kept(sandbox: PistonSandbox):
    """Descriptor-level writes reach Piston's raw stdout before the wrapper line and its raw stderr."""
    stdout = "written straight to fd 1\n" + _wrapper_line("completed", "captured\n", "")
    result = sandbox._parse_request_output(_piston_response(stdout, "written straight to fd 2\n"))

    assert result == {
        "process_status": "completed",
        "stdout": "written straight to fd 1\ncaptured\n",
        "stderr": "written straight to fd 2\n",
    }


@pytest.mark.parametrize("stdout", ["", "plain text\n", "[1, 2]\n", '{"unrelated": true}\n'])
def test_output_without_wrapper_result_is_returned_as_is(sandbox: PistonSandbox, stdout: str):
    result = sandbox._parse_request_output(_piston_response(stdout, "warning\n"))

    assert result == {"process_status": "completed", "stdout": stdout, "stderr": "warning\n"}


def test_nonzero_exit_code_is_an_error(sandbox: PistonSandbox):
    result = sandbox._parse_request_output(_piston_response("", "SyntaxError: invalid syntax\n", code=1))

    assert result == {"process_status": "error", "stdout": "", "stderr": "SyntaxError: invalid syntax\n"}


@pytest.mark.parametrize(
    "code, expected_status, expected_stdout, expected_in_stderr",
    [
        ("print('hello')", "completed", "hello\n\n", None),
        ("print('before')\n1 / 0", "error", "before\n\n", "ZeroDivisionError"),
        ("import os\nos.write(1, b'fd out\\n')\nos.write(2, b'fd err\\n')\nprint('hello')",
         "completed",
         "fd out\nhello\n\n",
         "fd err"),
        ("import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(42)'], check=True)",
         "completed",
         "42\n",
         None),
    ],
)
async def test_execute_code_returns_the_generated_code_result(sandbox: PistonSandbox,
                                                              code: str,
                                                              expected_status: str,
                                                              expected_stdout: str,
                                                              expected_in_stderr: str | None):
    """Run the script that ``execute_code`` builds the way Piston would and check what the tool returns."""

    def _run_like_piston(request: dict[str, Any], timeout_seconds: float) -> dict[str, str]:
        proc = subprocess.run([sys.executable, "-c", request["files"][0]["content"]],
                              capture_output=True,
                              text=True,
                              timeout=timeout_seconds,
                              check=False)
        return sandbox._parse_request_output(_piston_response(proc.stdout, proc.stderr, proc.returncode))

    with mock.patch.object(sandbox, "_send_request", side_effect=_run_like_piston):
        result = await sandbox.execute_code(code, timeout_seconds=30)

    assert result["process_status"] == expected_status
    assert result["stdout"] == expected_stdout
    if expected_in_stderr is None:
        assert result["stderr"] == ""
    else:
        assert expected_in_stderr in result["stderr"]
