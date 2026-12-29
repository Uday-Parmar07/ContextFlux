"""Native Codex envelope recognition and conservative rejection without model calls."""

import pytest

from contextflux.core.tool_outputs import analyze, describe, parse_output
from contextflux.metrics.gateway import ToolDiagnostics

EXEC = "Wall time: 1.2500 seconds\nProcess exited with code 0\nOutput:\n"
FULL = "Chunk ID: abc123\n" + EXEC.replace("Output:", "Original token count: 148\nOutput:")
SHELL = "Exit code: 0\nWall time: 0 seconds\nOutput:\n"
MCP = "Wall time: 1.2500 seconds\nOutput:"
SCRIPT = "Script completed\nWall time 0.8 seconds\nOutput:\n"
OVERHEAD = (
    "Script completed\nWall time 1.250 seconds (code-mode 1.251 seconds; "
    "overhead -0.001 seconds)\nOutput:\n"
)
DATA = r'{ "a" : [true, 1, null, -0.00100e+21, 123456789012345678901], "s": "  } \"\u0041 雪" }'
SMALL = r'{"a":[true,1,null,-0.00100e+21,123456789012345678901],"s":"  } \"\u0041 雪"}'


def blocks(*values):
    return [{"type": "input_text", "text": value} for value in values]


def pair(name, output, args="{}"):
    kind = "custom_tool_call" if name in ("exec", "apply_patch") else "function_call"
    return [
        {"type": kind, "call_id": "c", "name": name, "arguments": args},
        {"type": kind + "_output", "call_id": "c", "output": output},
    ]


@pytest.mark.parametrize(
    "name,header,fmt,structured",
    [
        ("exec_command", EXEC, "unified_exec", False),
        ("exec_command", FULL, "unified_exec", False),
        ("shell", SHELL, "shell", False),
        ("shell_command", SHELL.replace("0 seconds", "0.3 seconds"), "shell", False),
        ("lookup", MCP + "\n", "mcp_text", False),
        ("lookup", MCP, "mcp_items", True),
        ("exec", SCRIPT, "code_mode", True),
        ("exec", OVERHEAD, "code_mode", True),
        ("wait", SCRIPT, "code_mode", True),
    ],
)
@pytest.mark.parametrize("proxy", [True, False])
def test_complete_native_payload(name, header, fmt, structured, proxy):
    def wrap(text):
        value = " \n" + text + "\r\n"
        return blocks(header, value) if structured else header + value

    call, item = pair(name, wrap(DATA))
    form, candidate, reason = parse_output(call, item, proxy=proxy)
    assert form == fmt and reason is None
    assert candidate.replace(item) == item | {"output": wrap(SMALL)}
    assert item["output"] == wrap(DATA)
    assert DATA not in repr(candidate)


@pytest.mark.parametrize(
    "name,output,reason",
    [
        ("exec_command", FULL[:-1] + DATA, "unfinished_or_failed"),
        ("exec_command", FULL.replace("code 0", "code 2") + DATA, "unfinished_or_failed"),
        (
            "exec_command",
            FULL.replace("exited with code 0", "running with session ID 10") + DATA,
            "unfinished_or_failed",
        ),
        ("exec_command", FULL + "Warning: truncated output\n" + DATA, "truncated_output"),
        ("exec_command", EXEC + '{"s":"…50 tokens truncated…"}', "truncated_output"),
        (
            "shell",
            SHELL.replace("Output:", "Total output lines: 123\nOutput:") + DATA,
            "truncated_output",
        ),
        ("exec_command", EXEC + DATA + "\nDone", "invalid_json"),
        ("exec_command", EXEC + DATA + DATA, "invalid_json"),
        ("exec_command", EXEC + DATA[:-1], "invalid_json"),
        ("exec_command", EXEC + "const value = " + DATA, "mixed_text"),
        ("exec_command", EXEC + "[NaN]", "invalid_json"),
        ("exec_command", EXEC + "1 passed", "non_json_output"),
        ("exec_command", EXEC + r'{"a": 1,"\u0061": 2}', "duplicate_keys"),
        ("exec_command", EXEC + r'{"nested":[{"\u0070ath": "private"}]}', "protected_content"),
        ("exec_command", EXEC + '{"$contextflux": 1}', "reserved_marker"),
        ("exec_command", EXEC + "[" + "0," * 33000 + "0]", "output_limit"),
        ("exec_command", DATA, "protected_content"),
        ("write_stdin", EXEC + DATA, "protected_content"),
        ("read_file", MCP + "\n" + DATA, "protected_content"),
        ("lookup", blocks(MCP, DATA, DATA), "unsupported_format"),
        ("lookup", blocks("unknown:", DATA), "unsupported_envelope"),
        (
            "lookup",
            blocks(MCP) + [{"type": "input_image", "image_url": "private"}],
            "unsupported_format",
        ),
        ("exec", blocks(SCRIPT.replace("completed", "failed"), DATA), "unsupported_envelope"),
        (
            "exec",
            blocks("Script running with cell ID 1\nWall time 0.1 seconds\nOutput:\n", DATA),
            "unsupported_envelope",
        ),
        ("exec", blocks(SCRIPT, "~~~json\n" + DATA + "\n~~~"), "mixed_text"),
        ("apply_patch", blocks(SCRIPT, DATA), "unsupported_envelope"),
        ("lookup", {"output": DATA}, "unsupported_format"),
    ],
)
def test_no_fragment_extraction(name, output, reason):
    _, candidate, rejection = parse_output(*pair(name, output), proxy=True)
    assert candidate is None and rejection == reason


@pytest.mark.parametrize(
    "args", ["bad", "[]", '{"cmd":"cat settings.json"}', '{"command":["rg","-l","result"]}']
)
def test_protect_file_reads_and_invalid_commands(args):
    assert parse_output(*pair("exec_command", EXEC + DATA, args), proxy=True)[2] == (
        "protected_content"
    )


@pytest.mark.parametrize("case", ["duplicate", "missing", "unpaired", "wrong_kind", "wrong_name"])
def test_identity(case):
    call, output = pair("exec", blocks(SCRIPT, DATA))
    items = [call, output]
    if case == "duplicate":
        items.append(output)
    if case == "missing":
        del call["call_id"]
    if case == "unpaired":
        call["call_id"] = "unrelated"
    if case == "wrong_kind":
        output["type"] = "function_call_output"
    if case == "wrong_name":
        output["name"] = "other"
    candidates, reason = analyze(items, proxy=True, report=ToolDiagnostics())
    assert not candidates and reason in ("ambiguous_call", "unpaired_output")


def test_no_tools_and_unknown_item_type_are_sanitized():
    report = ToolDiagnostics()
    items = [{"type": "message", "content": "private"}, {"type": "private"}, {"type": {}}]
    describe(items, report)
    assert analyze(items, proxy=True, report=report) == ({}, "no_tool_outputs")
    assert report.items == {"other": 2, "message": 1}
    assert "private" not in report.model_dump_json()


def test_native_startup_tool_namespace_is_detected_as_a_definition():
    # The installed 0.168.0 prompt-input probe showed these startup item shapes.
    items = [
        {
            "type": "additional_tools",
            "id": "fixture-definition",
            "role": "developer",
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "tools": [
                        {"type": "custom", "name": "exec"},
                    ],
                }
            ],
        },
        *[
            {
                "type": "message",
                "role": role,
                "id": f"fixture-{i}",
                "internal_chat_message_metadata_passthrough": {"turn_id": "private-fixture"},
                "content": [{"type": "input_text", "text": "private fixture"}],
            }
            for i, role in enumerate(["developer"] * 4 + ["user"] * 2)
        ],
    ]
    report = ToolDiagnostics()
    describe(items, report)
    assert analyze(items, proxy=True, report=report) == ({}, "no_tool_outputs")
    assert report.detection_performed and report.json_candidate_count == 0
    assert report.items == {"additional_tools": 1, "message": 6}
    assert report.decisions["output_items"] == 0
    output = report.model_dump_json()
    assert all(text not in output for text in ("fixture", "functions", "turn_id"))
