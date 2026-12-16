from oracle import uxdesign
from oracle.solvers import design


def test_ui_tasks_get_the_designer():
    b = uxdesign.agent_brief("build a landing page for my mastering app", True)
    assert "UX/UI DESIGNER" in b and "review" in b


def test_non_ui_tasks_do_not():
    assert uxdesign.agent_brief("fix the off-by-one in the parser", False) == ""


def test_design_engine_uses_the_brief():
    assert "UX/UI DESIGNER" in design.DESIGN_SYSTEM
