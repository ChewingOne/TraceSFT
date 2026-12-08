"""Resolve pre-package import names used by frozen sources and older clients."""

import sys
from importlib import import_module
from importlib.util import spec_from_loader


# New application code imports the packages directly. Each old name must return
# the same module object, including its real __file__ for source hashes.
_MOVED = {
    "attempt_history": "storage.attempt_history",
    "autodl": "cloud.controller",
    "autodl_provider": "cloud.provider",
    "contracts": "engine.contracts",
    "deepseek_judge": "engine.deepseek_judge",
    "diagnosis": "engine.diagnosis",
    "evaluation": "engine.evaluation",
    "execution": "engine.execution",
    "experiments": "engine.experiments",
    "finance": "engine.finance",
    "inference": "engine.inference",
    "monetary_difference": "engine.monetary_difference",
    "remote_execution": "engine.remote_execution",
    "review": "engine.review",
    "sft_assistant": "sft.assistant",
    "sft_cli": "sft.operations",
    "sft_compare": "engine.sft_compare",
    "sft_data": "sft.data",
    "sft_experiment_cli": "cli.experiments",
    "sft_experiment_worker": "sft.worker",
    "sft_experiments": "sft.experiments",
    "sft_repair": "sft.repair",
    "store": "storage.store",
    "tatqa": "engine.tatqa",
    "training": "sft.training",
    "verification": "engine.verification",
    "web_design": "workbench.design",
    "web_experiments": "workbench.experiments",
    "web_parts": "workbench.components",
    "web_review": "workbench.review",
    "web_sft": "workbench.sft",
    "web_sft_experiments": "workbench.sft_experiments",
    "worker": "engine.worker",
    "workflow": "engine.workflow",
}
_ALIASES = {f"thesis_system.{old}": f"thesis_system.{new}" for old, new in _MOVED.items()}


class _LegacyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _ALIASES:
            return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        implementation = import_module(_ALIASES[name])
        if name == "thesis_system.sft_cli":
            # This module formerly exposed both application operations and CLI handlers.
            from .cli import sft

            for attribute in ("TARGETS", "register_commands", "run_command", "run_repair_command"):
                setattr(implementation, attribute, getattr(sft, attribute))
        sys.modules[name] = implementation


legacy_imports = _LegacyImports()
