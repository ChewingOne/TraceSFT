"""Dispatch ordinary evaluation and deterministic verification under one workspace lock."""

from thesis_system.engine.execution import _error_text, _evaluate_pending
from thesis_system.engine.remote_execution import evaluate_pending as evaluate_with_deepseek
from thesis_system.engine.verification import is_verification, process_verification


def run_worker(store, *, once=False):
    finished = []
    with store.worker_lock():
        while (run := store.claim_run(include_verification=True, include_remote_judges=True)) is not None:
            run_id = run["run_id"]
            config = run["config"]
            try:
                if is_verification(config):
                    process_verification(store, run_id)
                elif config.get("judge_backend") == "deepseek":
                    evaluate_with_deepseek(store, run_id, run["dataset_id"], config)
                else:
                    _evaluate_pending(store, run_id, run["dataset_id"], config)
            except KeyboardInterrupt:
                store.finish_run(run_id, error="任务已中断，可继续处理未完成样本。")
                raise
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                finished.append(store.finish_run(run_id, error=_error_text(exc)))
            else:
                finished.append(store.finish_run(run_id))
            if once:
                break
    return finished
