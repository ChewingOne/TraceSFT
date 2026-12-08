"""Command-line entry point for the thesis system."""

import argparse
import json
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from thesis_system.engine.contracts import ROLE_SPLITS, read_dataset, require_disjoint
from thesis_system.engine.evaluation import JUDGE_MODES
from thesis_system.engine.execution import EVAL_SPLITS, PROVIDERS, summarize
from thesis_system.engine.finance import generate_demo, generate_pilot
from thesis_system.engine.verification import STAGE_IDS, create_verification
from thesis_system.storage.store import Store, atomic_write, jsonl


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _parse_args():
    parser = argparse.ArgumentParser(prog="python -m thesis_system")
    parser.add_argument("--state-dir", type=Path, default=Path(".thesis/state"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="Inspect the local Python and training hardware")
    demo = commands.add_parser("demo", help="Generate synthetic smoke data and register runtime snapshots")
    demo.add_argument("--out", type=Path, default=Path(".thesis/demo"))
    pilot = commands.add_parser("pilot", help="Generate the separate synthetic SFT pilot snapshots")
    pilot.add_argument("--out", type=Path, default=Path(".thesis/pilot"))
    reference = commands.add_parser("reference-demo", help="Register synthetic reference cases and disjoint evaluation questions")
    reference.add_argument("--out", type=Path, default=Path(".thesis/reference-demo"))
    public = commands.add_parser("public-demo", help="Register the pinned TAT-QA public sample")
    public.add_argument("--out", type=Path, default=Path(".thesis/public"))
    public.add_argument("--source", type=Path, help="Use a local copy of the pinned TAT-QA JSON file")
    public.add_argument("--count", type=int, default=10)
    for command in ("validate", "register"):
        subparser = commands.add_parser(command)
        subparser.add_argument("role", choices=ROLE_SPLITS)
        subparser.add_argument("file", type=Path)
    commands.add_parser("datasets", help="List registered dataset versions")
    check = commands.add_parser("check-splits", help="Check registered train/eval snapshots for shared IDs")
    check.add_argument("train_id")
    check.add_argument("eval_id")
    commands.add_parser("runs", help="List jobs and their status")
    submit = commands.add_parser("submit", help="Queue an evaluation of a selected split")
    submit.add_argument("dataset_id")
    submit.add_argument("--split", required=True, choices=EVAL_SPLITS)
    submit.add_argument("--provider", choices=PROVIDERS, default="mlx-smoke")
    submit.add_argument("--judge-mode", choices=JUDGE_MODES, default="rules")
    submit.add_argument("--max-tokens", type=int)
    rejudge = commands.add_parser("rejudge", help="Queue another evaluation using archived responses")
    rejudge.add_argument("run_id")
    rejudge.add_argument("--judge-mode", required=True, choices=JUDGE_MODES)
    for cmd in (submit, rejudge):
        cmd.add_argument("--judge-backend", choices=("deepseek", "local"),
                         help="Hybrid judge backend (default: deepseek; local replays the original MLX judge)")
        cmd.add_argument("--judge-model", help="DeepSeek model ID (default: deepseek-v4-pro)")
    verify = commands.add_parser("verify-verdicts", help="Queue a deterministic check of archived hybrid verdicts")
    verify.add_argument("run_id")
    verify.add_argument("--stage", choices=STAGE_IDS, default=STAGE_IDS[0])
    worker = commands.add_parser("worker", help="Process queued jobs with a local worker")
    worker.add_argument("--once", action="store_true", help="Process at most one job")
    resume = commands.add_parser("resume", help="Requeue unfinished items of a failed or interrupted job")
    resume.add_argument("run_id")
    report = commands.add_parser("report", help="Summarize and optionally export all persisted sample results")
    report.add_argument("run_id")
    report.add_argument("--out", type=Path)
    attempts = commands.add_parser("attempts", help="Read recorded execution attempts and prior failures")
    attempts.add_argument("run_id")
    attempts.add_argument("--sample-id")
    attempts.add_argument("--out", type=Path)
    score = commands.add_parser("score-public", help="Score TAT-QA predictions using a separate gold file")
    score.add_argument("run_id")
    score.add_argument("oracle", type=Path)
    score.add_argument("--out", type=Path)
    diagnosis = commands.add_parser("diagnose", help="Search a reference corpus for verifiable related cases")
    diagnosis.add_argument("run_id")
    diagnosis.add_argument("reference_id")
    diagnosis.add_argument("--top-k", type=int, default=8)
    diagnosis.add_argument("--out", type=Path)
    repair = commands.add_parser("plan-repair", help="Prepare an auditable reference repair plan")
    repair.add_argument("diagnosis_id")
    repair.add_argument("--strategy", choices=("diagnosis", "general_quality"), default="diagnosis")
    repair.add_argument("--budget", type=int, default=5)
    repair.add_argument("--out", type=Path)
    commit = commands.add_parser("commit-repair", help="Validate and publish an immutable reference child snapshot")
    commit.add_argument("repair_id")
    commit.add_argument("--out", type=Path)
    compare = commands.add_parser("compare", help="Compare evaluation runs with input and answer alignment checks")
    compare.add_argument("run_ids", nargs="+")
    compare.add_argument("--out", type=Path)
    pair = commands.add_parser("compare-pairs", help="Compare decisions on the exact same archived responses")
    pair.add_argument("base_run_id")
    pair.add_argument("candidate_run_id")
    pair.add_argument("--out", type=Path)
    review = commands.add_parser("review", help="Record an independent review for an archived answer")
    review.add_argument("run_id")
    review.add_argument("sample_id")
    review.add_argument("status", choices=("pass", "fail", "unresolved"))
    review.add_argument("--reason", required=True)
    review.add_argument("--reviewer", default="local")
    review.add_argument("--response-hash")
    review_report = commands.add_parser("review-report", help="Export human–machine agreement and review coverage")
    review_report.add_argument("run_id")
    review_report.add_argument("--out", type=Path)
    export = commands.add_parser("export-training", help="Export a pinned ShareGPT and QLoRA training bundle")
    export.add_argument("dataset_id")
    export.add_argument("out", type=Path)
    export.add_argument("--base-model")
    export.add_argument("--revision")
    export.add_argument("--template", default="qwen3")
    export.add_argument("--config", type=Path, help="JSON object of training parameter overrides")
    from thesis_system.cloud.controller import register_cli
    from thesis_system.cli.sft import register_commands

    register_commands(commands)
    register_cli(commands)
    return parser.parse_args()


def _env():
    nvidia_smi = shutil.which("nvidia-smi")
    devices = None
    if nvidia_smi:
        query = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if query.returncode == 0:
            devices = query.stdout.strip().splitlines()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "nvidia_devices": devices,
    }


def _check_splits(train, evaluation):
    require_disjoint(train, evaluation)
    return {"train_records": len(train), "eval_records": len(evaluation), "overlap": 0}


def _write_generated(store, dataset, output):
    _check_splits(dataset["train"], dataset["eval"])
    train, evaluation, oracle = (jsonl(dataset[key]) for key in ("train", "eval", "oracle"))
    files = {
        "train": output / "runtime" / "train.jsonl",
        "evaluation": output / "runtime" / "eval.jsonl",
        "oracle": output / "private_oracle" / "gold.jsonl",
    }
    _immutable_files(dict(zip(files.values(), (train, evaluation, oracle))))
    return {
        "train": store.register_bytes(train, "sft_train"),
        "evaluation": store.register_bytes(evaluation, "eval_input"),
        "products": len({record["product_id"] for record in dataset["train"] + dataset["eval"]}),
        "oracle_path": str(files["oracle"]),
    }


def _immutable_files(files):
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"输出路径中已有不同内容：{path}")
    for path, content in files.items():
        if not path.exists():
            atomic_write(path, content)


def _write_reference_demo(store, corpus, output):
    require_disjoint(corpus["reference"], corpus["eval"])
    reference, evaluation, oracle = (jsonl(corpus[key]) for key in ("reference", "eval", "oracle"))
    oracle_path = output / "private_oracle" / "gold.jsonl"
    files = {
        output / "runtime" / "reference.jsonl": reference,
        output / "runtime" / "eval.jsonl": evaluation,
        oracle_path: oracle,
    }
    if "attribution" in corpus:
        files[output / "attribution.json"] = _json_bytes(corpus["attribution"])
    _immutable_files(files)
    return {
        "reference": store.register_bytes(reference, "reference_qa"),
        "evaluation": store.register_bytes(evaluation, "eval_input"),
        "oracle_path": str(oracle_path),
    }


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _export_result(value, out, metrics_only=False):
    if out is not None:
        atomic_write(out, _json_bytes(value))
    if metrics_only:
        value = {key: part for key, part in value.items() if key not in {"findings", "items", "patches"}}
    _print(value)


def _workflow_command(store, args):
    from thesis_system.engine.workflow import Workflow

    workflow = Workflow(store)
    if args.command == "diagnose":
        value = workflow.create_diagnosis(args.run_id, args.reference_id, args.top_k)
    elif args.command == "plan-repair":
        value = workflow.create_repair(args.diagnosis_id, args.strategy, args.budget)
    elif args.command == "commit-repair":
        value = workflow.commit_repair(args.repair_id)
    else:
        value = workflow.compare(args.run_ids)
    _export_result(value, args.out, metrics_only=args.out is not None)


def _public_demo(store, args):
    from thesis_system.engine.tatqa import build_fixture, fetch_source

    cached = args.out / "private_oracle" / "upstream.json"
    source = args.source if args.source is not None else cached if cached.exists() else None
    data = source.read_bytes() if source is not None else fetch_source()
    corpus = build_fixture(data, count=args.count)
    _immutable_files({cached: data})
    return _write_reference_demo(store, corpus, args.out)


def _run(args):
    if hasattr(args, "autodl_handler"):
        return args.autodl_handler(args)
    if args.command == "env":
        _print(_env())
        return 0
    if args.command == "validate":
        _print({"role": args.role, "records": len(read_dataset(args.file, args.role))})
        return 0
    store = Store(args.state_dir)
    if args.command == "demo":
        _print(_write_generated(store, generate_demo(), args.out))
    elif args.command == "pilot":
        _print(_write_generated(store, generate_pilot(), args.out))
    elif args.command == "reference-demo":
        from thesis_system.engine.diagnosis import make_reference_fixture

        demo = generate_demo()
        _print(_write_reference_demo(store, {**demo, "reference": make_reference_fixture()}, args.out))
    elif args.command == "public-demo":
        _print(_public_demo(store, args))
    elif args.command == "register":
        _print(store.register_bytes(args.file.read_bytes(), args.role))
    elif args.command == "datasets":
        _print(store.list_datasets())
    elif args.command == "check-splits":
        if store.get_dataset(args.train_id)["role"] not in ("sft_train", "reference_qa") or store.get_dataset(args.eval_id)["role"] != "eval_input":
            raise ValueError("请依次提供参考库或训练快照与 eval_input 版本。")
        _print(_check_splits(store.read_records(args.train_id), store.read_records(args.eval_id)))
    elif args.command == "runs":
        _print(store.list_runs())
    elif args.command == "submit":
        config = {"provider": args.provider, "split": args.split, "judge_mode": args.judge_mode,
                  "judge_backend": args.judge_backend or ("deepseek" if args.judge_mode == "hybrid" else "local"),
                  "judge_model": args.judge_model}
        if args.max_tokens is not None:
            config["max_tokens"] = args.max_tokens
        _print(store.create_run(args.dataset_id, config))
    elif args.command == "rejudge":
        backend = args.judge_backend or ("deepseek" if args.judge_mode == "hybrid" else "local")
        _print(store.create_replay(args.run_id, args.judge_mode, judge_backend=backend, judge_model=args.judge_model))
    elif args.command == "verify-verdicts":
        _print(create_verification(store, args.run_id, args.stage))
    elif args.command == "worker":
        from thesis_system.engine.worker import run_worker

        runs = run_worker(store, once=args.once)
        _print(runs)
        return int(any(run["status"] == "failed" for run in runs))
    elif args.command == "resume":
        _print(store.resume_run(args.run_id))
    elif args.command == "report":
        _export_result(summarize(store, args.run_id), args.out, metrics_only=True)
    elif args.command == "attempts":
        report = store.list_attempts(args.run_id, args.sample_id)
        if args.out is not None:
            atomic_write(args.out, _json_bytes(report))
            report = {key: value for key, value in report.items() if key not in {"attempts", "samples"}}
        _print(report)
    elif args.command == "score-public":
        from thesis_system.engine.tatqa import score_predictions

        labels = [json.loads(line) for line in args.oracle.read_text(encoding="utf-8").splitlines()]
        score = score_predictions(summarize(store, args.run_id), labels)
        _export_result(score, args.out, metrics_only=args.out is not None)
    elif args.command in {"diagnose", "plan-repair", "commit-repair", "compare"}:
        _workflow_command(store, args)
    elif args.command == "compare-pairs":
        from thesis_system.engine.experiments import compare_pairs

        result = compare_pairs(store, args.base_run_id, args.candidate_run_id)
        if args.out is not None:
            atomic_write(args.out, _json_bytes(result))
        _print({key: result[key] for key in ("alignment", "metrics", "transitions")})
    elif args.command in {"review", "review-report"}:
        from thesis_system.engine.review import ReviewService

        service = ReviewService(store)
        if args.command == "review":
            _print(service.save_review(
                args.run_id, args.sample_id, args.status, args.reason, args.reviewer,
                expected_response_hash=args.response_hash,
            ))
        else:
            _export_result(service.compare(args.run_id), args.out, metrics_only=True)
    elif args.command == "export-training":
        from thesis_system.sft.operations import export_from_store

        _print(export_from_store(store, args.dataset_id, args.out, model=args.base_model,
                                 revision=args.revision, template=args.template, config=args.config))
    elif args.command == "sft":
        from thesis_system.cli.sft import run_command

        try:
            result = run_command(store, args)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("SFT 输入或归档缺少有效字段，请核对命令与文件格式。") from exc
        _print(result)
        if args.sft_action == "experiment-worker" and args.once:
            return int(any(job["status"] == "failed" for job in result))
    return 0


def main():
    try:
        return _run(_parse_args())
    except KeyboardInterrupt:
        print("执行已中断。", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
