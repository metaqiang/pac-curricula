# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
#
# The BigCodeBench execution path in this file follows the public evaluator
# structure from https://github.com/bigcode-project/bigcodebench to keep the
# local validation behavior aligned with the benchmark's official unittest-based
# execution model.

import contextlib
import ast
import faulthandler
import io
import json
import multiprocessing as mp
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest


PASS = "pass"
FAIL = "fail"
TIMEOUT = "timeout"
TIMEOUT_LIMIT = 240.0
BIGCODEBENCH_MAX_RETURNED_FAILURES = 4
BIGCODEBENCH_MAX_TRACE_CHARS = 4096

ASSISTANT_MARKERS = (
    "Assistant:",
    "<|im_start|>assistant",
    "<|assistant|>",
    "<assistant>",
)
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
PYTHON_FENCE_PATTERN = re.compile(r"```python\s*(.*?)```", re.DOTALL | re.IGNORECASE)
GENERIC_FENCE_PATTERN = re.compile(r"```\s*(.*?)```", re.DOTALL)


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = "stdin"


@contextlib.contextmanager
def swallow_subprocess_output():
    original_popen = subprocess.Popen
    original_run = subprocess.run

    def _popen_patch(*args, **kwargs):
        if kwargs.get("capture_output"):
            kwargs.pop("stdout", None)
            kwargs.pop("stderr", None)
        else:
            kwargs.setdefault("stdout", subprocess.PIPE)
            kwargs.setdefault("stderr", subprocess.PIPE)
        return original_popen(*args, **kwargs)

    def _run_patch(*args, **kwargs):
        if kwargs.get("capture_output"):
            kwargs.pop("stdout", None)
            kwargs.pop("stderr", None)
        else:
            kwargs.setdefault("stdout", subprocess.PIPE)
            kwargs.setdefault("stderr", subprocess.PIPE)
        return original_run(*args, **kwargs)

    subprocess.Popen = _popen_patch
    subprocess.run = _run_patch
    try:
        yield
    finally:
        subprocess.Popen = original_popen
        subprocess.run = original_run


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                with swallow_subprocess_output():
                    yield


@contextlib.contextmanager
def time_limit(seconds: float):

    def signal_handler(signum, frame):
        raise TimeoutException("Timed out")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def chdir(root: str):
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(cwd)


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


@contextlib.contextmanager
def safe_environment():
    original_kill = os.kill
    original_killpg = os.killpg
    original_system = os.system
    original_call = subprocess.call
    original_check_output = subprocess.check_output
    original_run = subprocess.run
    original_popen = subprocess.Popen
    original_os_popen = os.popen
    original_execv = os.execv
    original_execvp = os.execvp
    original_execvpe = os.execvpe

    current_pid = os.getpid()
    current_pgid = os.getpgid(current_pid)
    child_pids = []

    def safe_kill(pid, sig):
        try:
            if pid == current_pid or pid in child_pids:
                original_kill(pid, sig)
        except ProcessLookupError:
            pass

    def safe_killpg(pgid, sig):
        if pgid == current_pgid:
            original_killpg(pgid, sig)

    def safe_system(command):
        if "kill" in command or "killall" in command:
            return 0
        return original_system(command)

    def safe_call(command, *args, **kwargs):
        if isinstance(command, str) and ("kill" in command or "killall" in command):
            return 0
        return original_call(command, *args, **kwargs)

    def safe_check_output(command, *args, **kwargs):
        if isinstance(command, str) and "ps" in command:
            return b""
        return original_check_output(command, *args, **kwargs)

    def safe_run(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", "")
        if isinstance(cmd, str) and ("kill" in cmd or "killall" in cmd):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")
        return original_run(*args, **kwargs)

    class SafePopen(subprocess.Popen):

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("preexec_fn", os.setsid)
            super().__init__(*args, **kwargs)
            child_pids.append(self.pid)

        def kill(self):
            safe_kill(self.pid, signal.SIGTERM)

        def terminate(self):
            safe_kill(self.pid, signal.SIGTERM)

    def safe_os_popen(command):
        if "kill" in command or "killall" in command:
            return original_os_popen("echo blocked")
        return original_os_popen(command)

    def safe_exec(*args, **kwargs):
        return None

    os.kill = safe_kill
    os.killpg = safe_killpg
    os.system = safe_system
    subprocess.call = safe_call
    subprocess.check_output = safe_check_output
    subprocess.run = safe_run
    subprocess.Popen = SafePopen
    os.popen = safe_os_popen
    os.execv = safe_exec
    os.execvp = safe_exec
    os.execvpe = safe_exec

    try:
        yield
    finally:
        for pid in child_pids:
            try:
                original_kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                pass

        os.kill = original_kill
        os.killpg = original_killpg
        os.system = original_system
        subprocess.call = original_call
        subprocess.check_output = original_check_output
        subprocess.run = original_run
        subprocess.Popen = original_popen
        os.popen = original_os_popen
        os.execv = original_execv
        os.execvp = original_execvp
        os.execvpe = original_execvpe


def reliability_guard(max_as_limit, max_data_limit, max_stack_limit):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    if hasattr(time, "tzset"):
        os.environ["TZ"] = "UTC"
        time.tzset()

    if max_as_limit and max_data_limit and max_stack_limit:
        import resource

        max_as_bytes = int(max_as_limit * 1024 * 1024)
        max_data_bytes = int(max_data_limit * 1024 * 1024)
        max_stack_bytes = int(max_stack_limit * 1024 * 1024)

        try:
            resource.setrlimit(resource.RLIMIT_AS, (max_as_bytes, max_as_bytes))
            resource.setrlimit(resource.RLIMIT_DATA, (max_data_bytes, max_data_bytes))
            if platform.uname().system != "Darwin":
                resource.setrlimit(resource.RLIMIT_STACK, (max_stack_bytes, max_stack_bytes))
        except Exception:
            pass

    faulthandler.disable()

    import builtins

    builtins.exit = None
    builtins.quit = None


def _limit_child_resources(max_as_limit, max_data_limit, max_stack_limit):
    if not (max_as_limit and max_data_limit and max_stack_limit):
        return

    try:
        import resource
    except ImportError:
        return

    max_as_bytes = int(max_as_limit * 1024 * 1024)
    max_data_bytes = int(max_data_limit * 1024 * 1024)
    max_stack_bytes = int(max_stack_limit * 1024 * 1024)

    try:
        resource.setrlimit(resource.RLIMIT_AS, (max_as_bytes, max_as_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (max_data_bytes, max_data_bytes))
        if platform.uname().system != "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (max_stack_bytes, max_stack_bytes))
    except Exception:
        return


def _extract_assistant_response(solution_str):
    start_idx = -1
    marker_len = 0
    for marker in ASSISTANT_MARKERS:
        idx = solution_str.rfind(marker)
        if idx > start_idx:
            start_idx = idx
            marker_len = len(marker)

    if start_idx >= 0:
        return solution_str[start_idx + marker_len:].strip()
    return solution_str.strip()


def _extract_answer_block(solution_str):
    assistant_text = _extract_assistant_response(solution_str)
    matches = ANSWER_PATTERN.findall(assistant_text)
    answer_block = matches[-1].strip() if matches else assistant_text
    has_required_format = bool(THINK_PATTERN.search(assistant_text) and matches)
    return has_required_format, answer_block


def _extract_code(answer_block):
    python_blocks = PYTHON_FENCE_PATTERN.findall(answer_block)
    if python_blocks:
        return python_blocks[-1].strip()

    generic_blocks = GENERIC_FENCE_PATTERN.findall(answer_block)
    if generic_blocks:
        return generic_blocks[-1].strip()

    stripped = answer_block.strip()
    return stripped or None


def _syntax_check(code):
    try:
        ast.parse(code)
        return True
    except (MemoryError, SyntaxError, ValueError):
        return False


def _extract_longest_valid_python_span(text):
    lines = text.split("\n")
    longest_line_pair = (0, 0)
    longest_so_far = 0

    for i in range(len(lines)):
        for j in range(i, len(lines)):
            current_lines = "\n".join(lines[i : j + 1])
            if _syntax_check(current_lines):
                current_length = sum(1 for line in lines[i : j + 1] if line.strip())
                if current_length > longest_so_far:
                    longest_so_far = current_length
                    longest_line_pair = (i, j)

    return "\n".join(lines[longest_line_pair[0] : longest_line_pair[1] + 1]).strip()


def _parse_ast(code):
    try:
        return ast.parse(code)
    except (MemoryError, SyntaxError, ValueError):
        return None


def _get_assignment_name(target):
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, (ast.List, ast.Tuple)):
        for element in target.elts:
            name = _get_assignment_name(element)
            if name:
                return name
    return None


def _get_top_level_definition_name(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign):
        for target in node.targets:
            name = _get_assignment_name(target)
            if name:
                return name
    if isinstance(node, ast.AnnAssign):
        return _get_assignment_name(node.target)
    return None


def _get_node_source(code, node):
    segment = ast.get_source_segment(code, node)
    if segment is not None:
        return segment

    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
        return None

    lines = code.splitlines()
    start = max(0, node.lineno - 1)
    end = min(len(lines), node.end_lineno)
    if start >= end:
        return None
    return "\n".join(lines[start:end])


def _get_definition_dependencies(definition_nodes):
    name2deps = {}
    for name, node in definition_nodes:
        deps = {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name)
        }
        name2deps[name] = deps
    return name2deps


def _get_reachable_definitions(entry_point, call_graph):
    queue = [entry_point]
    visited = {entry_point}
    while queue:
        current = queue.pop(0)
        if current not in call_graph:
            continue
        for dependency in call_graph[current]:
            if dependency in call_graph and dependency not in visited:
                visited.add(dependency)
                queue.append(dependency)
    return visited


def _sanitize_bigcodebench_code(answer_block, entry_point):
    code = _extract_longest_valid_python_span(answer_block.strip())
    if not code:
        return None

    tree = _parse_ast(code)
    if tree is None:
        return code

    import_nodes = []
    definition_nodes = []
    class_names = set()
    function_names = set()
    variable_names = set()

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_nodes.append(node)
            continue

        if isinstance(node, ast.ClassDef):
            name = _get_top_level_definition_name(node)
            if name and name not in class_names and name not in function_names and name not in variable_names:
                definition_nodes.append((name, node))
                class_names.add(name)
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = _get_top_level_definition_name(node)
            if name and name not in function_names and name not in class_names and name not in variable_names:
                definition_nodes.append((name, node))
                function_names.add(name)
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            name = _get_top_level_definition_name(node)
            if name and name not in variable_names and name not in function_names and name not in class_names:
                definition_nodes.append((name, node))
                variable_names.add(name)

    reachable = None
    if entry_point:
        reachable = _get_reachable_definitions(
            entry_point=entry_point,
            call_graph=_get_definition_dependencies(definition_nodes),
        )

    sanitized_segments = []
    for node in import_nodes:
        node_source = _get_node_source(code, node)
        if node_source:
            sanitized_segments.append(node_source)

    for name, node in definition_nodes:
        if reachable is not None and name not in reachable:
            continue
        node_source = _get_node_source(code, node)
        if node_source:
            sanitized_segments.append(node_source)

    sanitized_code = "\n".join(sanitized_segments).strip()
    if not sanitized_code:
        return code
    return sanitized_code


def _extract_bigcodebench_code(solution_str, entry_point):
    assistant_text = _extract_assistant_response(solution_str)
    matches = ANSWER_PATTERN.findall(assistant_text)
    answer_block = matches[-1].strip() if matches else THINK_PATTERN.sub("", assistant_text).strip()
    if not answer_block:
        return None
    return _sanitize_bigcodebench_code(answer_block, entry_point)


def _normalize_ground_truth(ground_truth):
    if isinstance(ground_truth, dict):
        return ground_truth
    if isinstance(ground_truth, str):
        return json.loads(ground_truth)
    raise TypeError(f"Unsupported ground truth type: {type(ground_truth)}")


def _has_payload(value):
    return value is not None


def _is_bigcodebench_ground_truth(ground_truth):
    return (
        isinstance(ground_truth, dict)
        and ground_truth.get("task_id") is not None
        and _has_payload(ground_truth.get("test"))
        and _has_payload(ground_truth.get("entry_point"))
    )


def _normalize_output(text):
    lines = str(text).strip().splitlines()
    return "\n".join(line.rstrip() for line in lines)


def _get_env_int(name, default, minimum):
    try:
        value = int(os.getenv(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, value)


def _get_env_float(name, default, minimum=None):
    try:
        value = float(os.getenv(name, default))
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _truncate_text(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...<truncated {len(text) - limit} chars>"


class _CappedTestResult(unittest.TestResult):

    def __init__(self, max_failures, max_trace_chars):
        super().__init__()
        self.max_failures = max_failures
        self.max_trace_chars = max_trace_chars
        self.failure_count = 0
        self.error_count = 0

    def addFailure(self, test, err):
        self.failure_count += 1
        if len(self.failures) < self.max_failures:
            trace = self._exc_info_to_string(err, test)
            self.failures.append((test, _truncate_text(trace, self.max_trace_chars)))

    def addError(self, test, err):
        self.error_count += 1
        if len(self.errors) < self.max_failures:
            trace = self._exc_info_to_string(err, test)
            self.errors.append((test, _truncate_text(trace, self.max_trace_chars)))


def _summarize_bigcodebench_issues(test_result):
    failures_and_errors = test_result.failures + test_result.errors
    if not failures_and_errors:
        return {}

    max_failures = _get_env_int("BIGCODEBENCH_MAX_RETURNED_FAILURES", BIGCODEBENCH_MAX_RETURNED_FAILURES, 1)

    issues = {
        "_summary": {
            "failures": getattr(test_result, "failure_count", len(test_result.failures)),
            "errors": getattr(test_result, "error_count", len(test_result.errors)),
            "returned": min(len(failures_and_errors), max_failures),
            "truncated": (
                getattr(test_result, "failure_count", len(test_result.failures))
                + getattr(test_result, "error_count", len(test_result.errors))
            ) > max_failures,
        }
    }
    for test, trace in failures_and_errors[:max_failures]:
        issues[test.id().split(".")[-1]] = trace
    return issues


def _safe_send_result(conn, passed, details):
    try:
        conn.send((passed, details))
        return
    except BaseException:
        fallback = (
            False,
            {
                "ALL": "worker_result_send_failed",
                "_summary": {
                    "passed": bool(passed),
                },
            },
        )
        try:
            conn.send(fallback)
        except BaseException:
            pass


def _run_python_script(source_code, stdin_data, timeout, max_as_limit, max_data_limit, max_stack_limit):
    with tempfile.TemporaryDirectory() as workdir:
        script_path = os.path.join(workdir, "solution.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(source_code)

        kwargs = {
            "args": [sys.executable, script_path],
            "cwd": workdir,
            "input": stdin_data,
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "env": {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "TF_CPP_MIN_LOG_LEVEL": "3",
                "TF_ENABLE_ONEDNN_OPTS": "0",
            },
        }

        if os.name != "nt":
            kwargs["preexec_fn"] = lambda: _limit_child_resources(
                max_as_limit=max_as_limit,
                max_data_limit=max_data_limit,
                max_stack_limit=max_stack_limit,
            )

        try:
            completed = subprocess.run(**kwargs)
            return {
                "timed_out": False,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "timed_out": True,
                "returncode": None,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
            }


def _run_functional_tests(solution_code, functional_code, timeout, max_as_limit, max_data_limit, max_stack_limit):
    result = _run_python_script(
        source_code=solution_code + "\n" + functional_code,
        stdin_data=None,
        timeout=timeout,
        max_as_limit=max_as_limit,
        max_data_limit=max_data_limit,
        max_stack_limit=max_stack_limit,
    )
    return (not result["timed_out"]) and result["returncode"] == 0


def _run_stdio_tests(solution_code, inputs, outputs, timeout, max_as_limit, max_data_limit, max_stack_limit):
    for stdin_data, expected_output in zip(inputs, outputs):
        result = _run_python_script(
            source_code=solution_code,
            stdin_data=stdin_data,
            timeout=timeout,
            max_as_limit=max_as_limit,
            max_data_limit=max_data_limit,
            max_stack_limit=max_stack_limit,
        )
        if result["timed_out"] or result["returncode"] != 0:
            return False
        if _normalize_output(result["stdout"]) != _normalize_output(expected_output):
            return False
    return True


def _bigcodebench_worker(conn, code, test_code, timeout, max_as_limit, max_data_limit, max_stack_limit):
    with safe_environment(), create_tempdir():
        import builtins

        module_name = "__test__"
        module = types.ModuleType(module_name)
        module.__dict__.update(
            {
                "__builtins__": builtins,
                "__file__": f"{module_name}.py",
                "__package__": None,
                "__doc__": None,
                "sys": sys,
                "os": os,
                "environ": os.environ,
            }
        )

        try:
            reliability_guard(max_as_limit, max_data_limit, max_stack_limit)
            max_failures = _get_env_int("BIGCODEBENCH_MAX_RETURNED_FAILURES", BIGCODEBENCH_MAX_RETURNED_FAILURES, 1)
            max_trace_chars = _get_env_int("BIGCODEBENCH_MAX_TRACE_CHARS", BIGCODEBENCH_MAX_TRACE_CHARS, 256)
            full_code = code + "\n" + test_code
            with swallow_io():
                exec(compile(full_code, f"{module_name}.py", "exec"), module.__dict__)
                sys.modules[module_name] = module
                test_cases = getattr(module, "TestCases")
                suite = unittest.TestLoader().loadTestsFromTestCase(test_cases)
                test_result = _CappedTestResult(max_failures=max_failures, max_trace_chars=max_trace_chars)
                with time_limit(timeout):
                    suite.run(test_result)

            issues = _summarize_bigcodebench_issues(test_result)
            _safe_send_result(conn, not issues, issues)
        except BaseException as exc:
            max_trace_chars = _get_env_int("BIGCODEBENCH_MAX_TRACE_CHARS", BIGCODEBENCH_MAX_TRACE_CHARS, 256)
            _safe_send_result(conn, False, {"ALL": _truncate_text(exc, max_trace_chars)})
        finally:
            conn.close()


def _run_bigcodebench_tests(test_code, entry_point, solution_code, timeout, min_time_limit, gt_time_limit, max_as_limit,
                            max_data_limit, max_stack_limit):
    del entry_point  # The official BigCodeBench unittest harness resolves the symbol directly in test_code.

    configured_timeout = TIMEOUT_LIMIT if timeout is None else float(timeout)
    effective_timeout = _get_env_float("BIGCODEBENCH_TIMEOUT_PER_TASK", configured_timeout, minimum=0.0)
    timeout = max(effective_timeout, float(min_time_limit), float(gt_time_limit)) + 1.0

    if "fork" in mp.get_all_start_methods():
        ctx = mp.get_context("fork")
    else:
        ctx = mp.get_context()

    parent_conn, child_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_bigcodebench_worker,
        args=(
            child_conn,
            solution_code,
            test_code,
            timeout,
            max_as_limit,
            max_data_limit,
            max_stack_limit,
        ),
    )
    process.start()
    child_conn.close()
    process.join(timeout=timeout + 1.0)

    if process.is_alive():
        process.terminate()
        time.sleep(0.1)
    if process.is_alive():
        process.kill()
        time.sleep(0.1)

    if parent_conn.poll():
        try:
            passed, details = parent_conn.recv()
            return passed, details
        except (EOFError, OSError):
            return False, {"ALL": "worker_connection_closed"}
    return False, {"ALL": TIMEOUT}


def compute_score(solution_str,
                  ground_truth,
                  method="strict",
                  format_score=0.1,
                  score=1.0,
                  timeout=10.0,
                  min_time_limit=1.0,
                  gt_time_limit=2.0,
                  max_as_limit=30 * 1024,
                  max_data_limit=30 * 1024,
                  max_stack_limit=10.0):
    del method

    ground_truth = _normalize_ground_truth(ground_truth)
    is_bigcodebench = _is_bigcodebench_ground_truth(ground_truth)

    if is_bigcodebench:
        solution_code = _extract_bigcodebench_code(
            solution_str=solution_str,
            entry_point=ground_truth.get("entry_point"),
        )
        if not solution_code:
            return 0.0
    else:
        format_ok, answer_block = _extract_answer_block(solution_str)
        solution_code = _extract_code(answer_block)
        if not format_ok or not solution_code:
            return -score - format_score

    functional_code = ground_truth.get("functional")
    stdio_inputs = ground_truth.get("inputs")
    stdio_outputs = ground_truth.get("outputs")
    unit_test_code = ground_truth.get("test")
    entry_point = ground_truth.get("entry_point")

    if _has_payload(functional_code):
        passed = _run_functional_tests(
            solution_code=solution_code,
            functional_code=functional_code,
            timeout=timeout,
            max_as_limit=max_as_limit,
            max_data_limit=max_data_limit,
            max_stack_limit=max_stack_limit,
        )
    elif _has_payload(stdio_inputs) and _has_payload(stdio_outputs):
        passed = _run_stdio_tests(
            solution_code=solution_code,
            inputs=stdio_inputs,
            outputs=stdio_outputs,
            timeout=timeout,
            max_as_limit=max_as_limit,
            max_data_limit=max_data_limit,
            max_stack_limit=max_stack_limit,
        )
    elif _has_payload(unit_test_code) and _has_payload(entry_point):
        passed, _ = _run_bigcodebench_tests(
            test_code=unit_test_code,
            entry_point=entry_point,
            solution_code=solution_code,
            timeout=None if is_bigcodebench else timeout,
            min_time_limit=min_time_limit,
            gt_time_limit=gt_time_limit,
            max_as_limit=max_as_limit,
            max_data_limit=max_data_limit,
            max_stack_limit=max_stack_limit,
        )
    else:
        raise ValueError(f"Unsupported code ground truth payload: {ground_truth.keys()}")

    if is_bigcodebench:
        return score if passed else 0.0

    if passed:
        return format_score + score
    return format_score


def get_code_compute_score(correct_score,
                           format_score,
                           timeout,
                           min_time_limit,
                           gt_time_limit,
                           max_as_limit,
                           max_data_limit,
                           max_stack_limit):
    return lambda solution_str, ground_truth: compute_score(
        solution_str=solution_str,
        ground_truth=ground_truth,
        format_score=format_score,
        score=correct_score,
        timeout=timeout,
        min_time_limit=min_time_limit,
        gt_time_limit=gt_time_limit,
        max_as_limit=max_as_limit,
        max_data_limit=max_data_limit,
        max_stack_limit=max_stack_limit,
    )
