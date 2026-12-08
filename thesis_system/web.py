"""Streamlit launcher and public page functions used by older workspaces."""

from thesis_system.workbench.app import main
from thesis_system.workbench.datasets import show_datasets
from thesis_system.workbench.design import show_overview
from thesis_system.workbench.diagnosis import show_comparison, show_diagnosis, show_repair
from thesis_system.workbench.experiments import show_paired_experiment
from thesis_system.workbench.labels import dataset_label, run_label
from thesis_system.workbench.results import result_status, show_results
from thesis_system.workbench.review import show_manual_review
from thesis_system.workbench.runs import judge_options, show_runs
from thesis_system.workbench.sft import show_sft

__all__ = [
    "main", "dataset_label", "run_label", "judge_options", "result_status",
    "show_overview", "show_datasets", "show_runs", "show_results", "show_manual_review", "show_diagnosis",
    "show_repair", "show_comparison", "show_paired_experiment", "show_sft",
]

if __name__ == "__main__":
    main()
