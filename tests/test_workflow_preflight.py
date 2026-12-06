"""Preflight catches mistakes only when a direct workflow SDK call is identifiable."""

from __future__ import annotations

import ast
from inspect import Parameter, signature
from textwrap import dedent

import pytest

from mindroom import workflow
from mindroom.workflow_runs.preflight import _ALIASES, _OPTIONS, preflight_sdk_issues
from mindroom.workflow_runs.start import preflight_source
from mindroom.workflow_runs.store import WorkflowRunStoreError


def test_preflight_reports_all_issues_in_source_order() -> None:
    """Recognized imports yield one diagnostic for each mistake, even in the same call or line."""
    source = dedent("""\
        import mindroom.workflow
        from mindroom import workflow as w
        from mindroom.workflow import agent as ask, foreach, parallel, run, shell, spawn, tool
        def main(args):
            ask('x', task='y', prompt='z', timout=5, agent='be', agent_name='fe')
            spawn('peer', name='other', title='editor', system='x', system_prompt='y', namee='typo')
            parallel([lambda: ask(x) for x in args])
            parallel(ask('x'), spawn('s').ask('y'), shell('cmd'), tool('kit.fn'))
            parallel([run('saved'), foreach(args, str), parallel(str)])
            w.shell('echo', work_dir='project')
            import mindroom.workflow as sdk; sdk.agent('x', extra=True); mindroom.workflow.agent(taks='x')
        """)
    with pytest.raises(WorkflowRunStoreError) as raised:
        preflight_source(source.encode())
    header, *diagnostics = str(raised.value).splitlines()
    assert header == "Workflow preflight found these issues:"
    assert [row.partition(",")[0] for row in diagnostics] == [
        *(["Line 5"] * 5),
        *(["Line 6"] * 5),
        "Line 7",
        *(["Line 8"] * 4),
        *(["Line 9"] * 3),
        "Line 10",
        "Line 11",
        "Line 11",
    ]
    message = str(raised.value)
    assert all(f"Did you mean {word}?" in message for word in ("timeout", "name", "workdir", "task"))
    assert "not both 'agent_name' and 'agent'" in message
    assert "not both 'system_prompt' and 'system'" in message
    assert "remove task=; the first positional argument already supplies it" in message
    assert "remove prompt=; the first positional argument already supplies it" in message
    assert "remove name=; the first positional argument already supplies it" in message
    assert "remove title=; the first positional argument already supplies it" in message
    assert "capture a loop variable" in message
    assert message.count("Wrap each branch in lambda:") == 7
    assert diagnostics[-2].endswith("unknown option 'extra'.")
    assert diagnostics[-1].endswith("unknown option 'taks'. Did you mean task?")


def test_preflight_leaves_dynamic_bindings_to_python() -> None:
    """Shadowing, import order, dynamic arguments, and explicitly bound lambdas do not trigger hints."""
    source = dedent("""\
        import functools
        late('x', bogus=True); from mindroom.workflow import agent as late
        from mindroom.workflow import agent, parallel, spawn as replaced
        from mindroom.workflow import shell as branch
        replaced = factory()
        def main(args):
            if args:
                from mindroom.workflow import shell
            def shadowed(agent):
                return agent('x', timout=5)
            agent('x', timout=5, **args)
            shell('x', timout=5)
            replaced(unknown=True)
            parallel(functools.partial(agent, 'x', timout=5))
            parallel([lambda x=x: agent(x) for x in args])
            parallel(agent('x'), **args)
            [branch('x', bogus=True) for branch in args]
            (lambda parallel: parallel(agent('x')))(args)
        async def helper(xs):
            return parallel([lambda x=x: str(x) async for x in xs])
        """)
    assert preflight_source(source.encode()) == source
    star = "from mindroom.workflow import agent\nfrom elsewhere import *\ndef main(args): agent(timout=2)\n"
    assert preflight_source(star.encode()) == star


def test_preflight_capture_analysis_ignores_symbol_table_syntax_errors() -> None:
    """The checker can skip a lambda whose synthetic scope does not compile."""
    tree = ast.parse("from mindroom.workflow import parallel\nparallel([lambda: [(y := x) for y in xs] for x in xs])")
    assert preflight_sdk_issues(tree) == []


@pytest.mark.parametrize("name", _OPTIONS)
def test_preflight_options_match_sdk_signature(name: str) -> None:
    """The stdlib-only checker must not flag a real SDK option or silently accept a removed one."""
    params = signature(getattr(workflow, name)).parameters
    keywords = {
        param.name
        for param in params.values()
        if param.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}
    }
    assert _OPTIONS[name] == keywords | set(_ALIASES.get(name, {}).values())
    assert _ALIASES.get(name, {}).keys() <= keywords
