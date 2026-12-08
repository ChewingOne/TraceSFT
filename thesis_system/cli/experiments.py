"""Command-line access to the same persistent workflow as the SFT workbench."""

from pathlib import Path

from thesis_system.engine.sft_compare import GROUPS
from thesis_system.sft.experiments import ASSISTANT_MODES, REPAIR_GROUPS, SPLITS, ExperimentService


def register_experiment_commands(commands):
    experiments = commands.add_parser("experiment", help="Manage persistent SFT experiments")
    sub = experiments.add_subparsers(dest="experiment_action", required=True)
    create = sub.add_parser("create", help="Create an experiment before or after protocol freeze")
    create.add_argument("title")
    create.add_argument("--objective", required=True)
    create.add_argument("--protocol-id")
    create.add_argument("--auto-assistant", action="store_true")
    sub.add_parser("list", help="List experiments")
    for name in ("show", "bind", "assistant-settings", "ask", "queue-autodl", "queue-autodl-config", "stage"):
        command = sub.add_parser(name)
        command.add_argument("experiment_id")
        if name == "bind":
            command.add_argument("protocol_id")
        elif name == "assistant-settings":
            command.add_argument("enabled", choices=("on", "off"))
        elif name == "ask":
            command.add_argument("question")
            command.add_argument("--mode", choices=sorted(ASSISTANT_MODES), default="auto")
        elif name in {"queue-autodl", "queue-autodl-config"}:
            command.add_argument("group", choices=GROUPS)
            command.add_argument("config", type=Path)
            command.add_argument("--no-auto-score", action="store_true")
            if name == "queue-autodl-config":
                command.add_argument("--split", choices=SPLITS, default="feedback")
        elif name == "stage":
            command.add_argument("stage_action", choices=("bundle", "score", "diagnose", "plan_repair",
                                                          "publish_repair", "select", "compare"))
            command.add_argument("--group", choices=GROUPS)
            command.add_argument("--split", choices=SPLITS, default="feedback")
            command.add_argument("--bundle", dest="bundle_path", type=Path)
            command.add_argument("--archive", dest="archive_path", type=Path)
            command.add_argument("--top-k", type=int)
            command.add_argument("--strategy", choices=REPAIR_GROUPS)
            command.add_argument("--budget", type=int)
            command.add_argument("--review", dest="review_path", type=Path)
            command.add_argument("--overrides", type=Path, help="JSON training parameter overrides")
    retry = sub.add_parser("retry", help="Requeue a failed local experiment job")
    retry.add_argument("job_id")
    experiments.set_defaults(experiment_handler=_run_experiment)

    worker = commands.add_parser("experiment-worker", help="Run the background SFT experiment worker")
    worker.add_argument("--once", action="store_true", help="Execute at most one job")
    worker.add_argument("--poll-seconds", type=float, default=5)
    worker.add_argument("--experiment-id")
    worker.set_defaults(experiment_handler=_run_worker)


def _run_experiment(store, args):
    from thesis_system.sft.operations import read_json

    service = ExperimentService(store)
    action = args.experiment_action
    if action == "list":
        return service.list_experiments()
    if action == "create":
        return service.create_experiment(args.title, args.objective, args.protocol_id, auto_assistant=args.auto_assistant)
    if action == "retry":
        return service.retry_job(args.job_id)
    experiment_id = args.experiment_id
    if action == "show":
        return service.get_experiment(experiment_id)
    if action == "bind":
        return service.bind_protocol(experiment_id, args.protocol_id)
    if action == "assistant-settings":
        return service.set_auto_assistant(experiment_id, args.enabled == "on")
    if action == "ask":
        return service.ask(experiment_id, args.question, mode=args.mode)
    if action == "queue-autodl":
        return service.queue_autodl(experiment_id, args.group, args.config, auto_score=not args.no_auto_score)
    if action == "queue-autodl-config":
        return service.queue_autodl_config(experiment_id, args.group, args.split, read_json(args.config),
                                           auto_score=not args.no_auto_score)
    options = {key: getattr(args, key) for key in (
        "bundle_path", "archive_path", "top_k", "strategy", "budget", "review_path",
    ) if getattr(args, key) is not None}
    if args.overrides is not None:
        options["overrides"] = read_json(args.overrides)
    return service.queue_stage(experiment_id, args.stage_action, group=args.group, split=args.split, options=options)


def _run_worker(store, args):
    from thesis_system.sft.worker import run_experiment_worker

    return run_experiment_worker(ExperimentService(store), once=args.once, poll_seconds=args.poll_seconds,
                                 experiment_id=args.experiment_id)
