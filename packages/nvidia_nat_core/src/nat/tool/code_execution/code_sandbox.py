# Copyright (c) 2024-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import abc
import json
import textwrap
from typing import Any
from urllib.parse import urljoin

import requests
import requests.adapters
from pydantic import HttpUrl

from nat.utils.type_utils import override

# Prefix of the line that holds the ``execute_code`` wrapper result in the sandbox stdout.
WRAPPER_RESULT_MARKER = "__nat_sandbox_result__:"


class Sandbox(abc.ABC):
    """Code execution sandbox.

    Args:
        host: Optional[str] = '127.0.0.1' - Host of the sandbox server.
            Can also be specified through NEMO_SKILLS_SANDBOX_HOST env var.
        port: Optional[str] = '5000' - Port of the sandbox server.
            Can also be specified through NEMO_SKILLS_SANDBOX_PORT env var.
        ssh_server: Optional[str] = None - SSH server for tunneling requests.
            Useful if server is running on slurm cluster to which there is an ssh access.
            Can also be specified through NEMO_SKILLS_SSH_SERVER env var.
        ssh_key_path: Optional[str] = None - Path to the ssh key for tunneling.
            Can also be specified through NEMO_SKILLS_SSH_KEY_PATH env var.
    """

    def __init__(
        self,
        *,
        uri: HttpUrl,
    ):
        self.url: str = self._get_execute_url(uri)
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_maxsize=1500, pool_connections=1500, max_retries=3)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        self.http_session: requests.Session = session

    def _send_request(self, request: dict[str, Any], timeout_seconds: float) -> dict[str, str]:
        output = self.http_session.post(
            url=self.url,
            data=json.dumps(request),
            timeout=timeout_seconds,
            headers={"Content-Type": "application/json"},
        )
        # retrying 502 errors
        if output.status_code == 502:
            raise requests.exceptions.Timeout

        return self._parse_request_output(output)

    @abc.abstractmethod
    def _parse_request_output(self, output: requests.Response) -> dict[str, str]:
        pass

    @abc.abstractmethod
    def _get_execute_url(self, uri: HttpUrl) -> str:
        pass

    @abc.abstractmethod
    def _prepare_request(self, generated_code: str, timeout_seconds: float) -> dict[str, Any]:
        pass

    async def execute_code(
        self,
        generated_code: str,
        timeout_seconds: float = 10.0,
        language: str = "python",
        max_output_characters: int = 1000,
    ) -> dict[str, str]:

        if language != "python":
            raise ValueError(f"Language {language} not supported")

        generated_code = generated_code.strip().strip("`")
        # Use json.dumps to properly escape the generated_code instead of repr()
        escaped_code = json.dumps(generated_code)
        code_to_execute = textwrap.dedent(f"""
            import traceback
            import json
            import os
            import warnings
            import contextlib
            import io
            warnings.filterwarnings('ignore')
            os.environ['OPENBLAS_NUM_THREADS'] = '16'

            generated_code = {escaped_code}

            stdout = io.StringIO()
            stderr = io.StringIO()

            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    exec(generated_code)
                    status = "completed"
                except Exception:
                    status = "error"
                    stderr.write(traceback.format_exc())
            stdout = stdout.getvalue()
            stderr = stderr.getvalue()
            if len(stdout) > {max_output_characters}:
                stdout = stdout[:{max_output_characters}] + "<output cut>"
            if len(stderr) > {max_output_characters}:
                stderr = stderr[:{max_output_characters}] + "<output cut>"
            if stdout:
                stdout += "\\n"
            if stderr:
                stderr += "\\n"
            output = {{"process_status": status, "stdout": stdout, "stderr": stderr}}
            print("\\n" + {WRAPPER_RESULT_MARKER!r} + json.dumps(output))
        """).strip()
        request = self._prepare_request(code_to_execute, timeout_seconds)
        try:
            return self._send_request(request, timeout_seconds)
        except requests.exceptions.Timeout:
            return {"process_status": "timeout", "stdout": "", "stderr": "Timed out\n"}


class PistonSandbox(Sandbox):
    """Piston sandbox (https://github.com/engineer-man/piston)"""

    @override
    def _get_execute_url(self, uri: HttpUrl) -> str:
        return urljoin(str(uri), "execute")

    @override
    def _parse_request_output(self, output: requests.Response) -> dict[str, str]:
        output_json = output.json()
        assert isinstance(output_json, dict)
        assert 'run' in output_json
        run_json = output_json['run']
        assert isinstance(run_json, dict)
        if run_json["code"] != 0:
            return {'process_status': "error", 'stdout': run_json['stdout'], 'stderr': run_json['stderr']}

        # The script built by ``execute_code`` captures the generated code's output and prints a single JSON record
        # with the real status, stdout and stderr, so a clean Piston exit only means the wrapper itself finished.
        # Output written straight to the descriptors (``os.write``, subprocesses, native code) bypasses that capture
        # and reaches Piston's raw stdout before the wrapper record and its raw stderr, so it is kept alongside.
        parsed = self._parse_wrapper_output(run_json['stdout'])
        if parsed is not None:
            raw_stdout, wrapper_result, trailing_stdout = parsed
            return {
                'process_status': wrapper_result['process_status'],
                'stdout': raw_stdout + wrapper_result['stdout'] + trailing_stdout,
                'stderr': run_json['stderr'] + wrapper_result['stderr'],
            }
        return {'process_status': "completed", 'stdout': run_json['stdout'], 'stderr': run_json['stderr']}

    @staticmethod
    def _parse_wrapper_output(stdout: str) -> tuple[str, dict[str, str], str] | None:
        """Split stdout around the ``execute_code`` wrapper record.

        Returns the output before the record, the result the record holds and the output after it, or None when there
        is no valid record. The wrapper writes a newline and ``WRAPPER_RESULT_MARKER`` before its JSON, so the record is
        found even when descriptor-level output before it does not end with a newline. The search includes that
        newline: JSON escapes newlines inside strings, so marker text in the captured stdout or stderr is never taken
        for the record. Only the JSON value is decoded, so output written after the record (for example by ``atexit``
        handlers during interpreter shutdown) does not discard the status, and a marker in that output that does not
        hold a valid record does not hide the record before it.
        """
        boundary = "\n" + WRAPPER_RESULT_MARKER
        # Shutdown output can repeat the marker after the record; take the last occurrence that holds a valid record.
        start = stdout.rfind(boundary)
        while start != -1:
            parsed = PistonSandbox._parse_wrapper_record(stdout, start, start + len(boundary))
            if parsed is not None:
                return parsed
            start = stdout.rfind(boundary, 0, start)
        return None

    @staticmethod
    def _parse_wrapper_record(stdout: str, start: int, record_start: int) -> tuple[str, dict[str, str], str] | None:
        """Decode the record whose marker starts at ``start`` and whose JSON starts at ``record_start``."""
        try:
            result, record_end = json.JSONDecoder().raw_decode(stdout, record_start)
        except (ValueError, RecursionError):
            return None
        if not isinstance(result, dict):
            return None
        fields = {key: result.get(key) for key in ("process_status", "stdout", "stderr")}
        if not all(isinstance(value, str) for value in fields.values()):
            return None
        # The newlines the wrapper writes around the record are not part of the output.
        trailing = stdout[record_end:]
        if trailing.startswith("\n"):
            trailing = trailing[1:]
        return stdout[:start], fields, trailing

    @override
    def _prepare_request(self, generated_code: str, timeout_seconds: float, **kwargs) -> dict[str, Any]:
        return {
            "language": "py",
            "version": "3.10.0",
            "files": [{
                "content": generated_code,
            }],
            "stdin": "",
            "args": [],
            "run_timeout": timeout_seconds * 1000.0,  # milliseconds
            "compile_memory_limit": -1,
            "run_memory_limit": -1,
        }


def get_sandbox(sandbox_type: str = "piston", **kwargs):
    """A helper function to make it easier to set sandbox through cmd."""
    if sandbox_type.lower().strip() != 'piston':
        raise ValueError(f"Sandbox type {sandbox_type} not supported. Supported types: piston")

    return PistonSandbox(**kwargs)
