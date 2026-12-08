"""SFT assistant exchanges and redesigned workbench views."""

import json
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from thesis_system import PROJECT_ROOT
from thesis_system.sft_experiments import ExperimentService
from thesis_system.store import Store
from thesis_system.workbench.components import _tsv_dataframe
from thesis_system.workbench.design import format_timestamp
from thesis_system.workbench.sft_experiments import _format_event_detail

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


class WorkbenchFormattingTest(unittest.TestCase):
    def test_tsv_dataframe_uses_first_row_as_unique_headers(self):
        frame = _tsv_dataframe([
            ["Metric", "2023", "2023", ""],
            ["Revenue", "120", "100", "notes"],
        ])
        self.assertEqual(list(frame.columns), ["Metric", "2023", "2023 (2)", "列 4"])
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["Metric"], "Revenue")

    def test_event_detail_and_timestamp_formatting(self):
        self.assertEqual(format_timestamp("2026-11-25T06:46:23.111866+00:00"), "2026-11-25 06:46:23")
        summary = _format_event_detail(
            "job_completed",
            {"action": "compare", "artifacts": ["comparison"], "error": None},
        )
        self.assertIn("模型对照", summary)
        self.assertIn("模型对照报告", summary)
        self.assertNotIn("{", summary)


@unittest.skipIf(AppTest is None, "Streamlit is an optional workbench dependency")
class ExperimentWorkbenchTest(unittest.TestCase):
    def test_identical_assistant_drafts_render_again_after_session_changes(self):
        with tempfile.TemporaryDirectory() as root:
            service = ExperimentService(Store(root))
            experiment = service.create_experiment("界面恢复测试", "规划可复现的训练与评测")
            experiment_id = experiment["experiment_id"]
            script = f"""
from thesis_system.store import Store
from thesis_system.web_sft import show_sft
show_sft(Store({root!r}))
"""
            draft = {
                "summary": "沿用固定的评测切分", "findings": [], "suggestions": [], "open_questions": [],
                "plan": {"goal": "固定开发集", "scope": "first_step", "max_steps": 2},
            }
            provider = Mock()
            provider.generate_messages.return_value = {
                "response": json.dumps(draft, ensure_ascii=False), "finish_reason": "stop",
            }
            with patch("thesis_system.sft_assistant.DeepSeekAssistant", return_value=provider):
                app = AppTest.from_string(script).run()
                self.assertFalse(app.exception)
                for _ in range(2):
                    question = next(field for field in app.text_area if field.label == "向实验助手提问")
                    question.set_value("如何规划这次实验？")
                    next(button for button in app.button if button.label == "发送给助手").click().run()
                    self.assertFalse(app.exception)
            fresh = AppTest.from_string(script).run()
            self.assertFalse(fresh.exception)
            self.assertEqual(len(fresh.chat_message), 4)
            history = service.get_experiment(experiment_id)["assistant_messages"]
            self.assertEqual([reply["summary"] for reply in history], [draft["summary"]] * 2)
            self.assertNotEqual(history[0]["message_id"], history[1]["message_id"])
            self.assertEqual(provider.generate_messages.call_count, 2)

    def test_all_eight_pages_render_without_exception(self):
        with tempfile.TemporaryDirectory() as root:
            service = ExperimentService(Store(root))
            service.create_experiment("八页渲染验证", "验证优化后的所有工作台页面与状态展示")
            pages = ["总览", "SFT 实验", "数据与版本", "任务与运行", "评测结果", "人工复核", "诊断证据", "修复与对比"]
            web_entry = str(PROJECT_ROOT / "thesis_system" / "web.py")
            with patch.object(sys, "argv", ["web.py", "--state-dir", root]):
                app = AppTest.from_file(web_entry, default_timeout=30).run()
                self.assertFalse(app.exception, app.exception)
                for page in pages:
                    app.sidebar.radio[0].set_value(page).run()
                    self.assertFalse(app.exception, f"{page}: {app.exception}")

    def test_english_tracesft_mode_renders_all_sft_tabs_without_exception(self):
        with tempfile.TemporaryDirectory() as root:
            service = ExperimentService(Store(root))
            service.create_experiment("TraceSFT Demo Study", "Verify English UI rendering")
            web_entry = str(PROJECT_ROOT / "thesis_system" / "web.py")
            with patch.object(sys, "argv", ["web.py", "--state-dir", root, "--lang", "en"]):
                app = AppTest.from_file(web_entry, default_timeout=30).run()
                self.assertFalse(app.exception, app.exception)
                app.sidebar.radio[0].set_value("SFT Experiments").run()
                self.assertFalse(app.exception, app.exception)
                tab_labels = [tab.label for tab in app.tabs]
                self.assertIn("Experiment Workflow", tab_labels)
                self.assertIn("Lineage & Audit", tab_labels)
                self.assertIn("Model Comparison", tab_labels)


if __name__ == "__main__":
    unittest.main()
