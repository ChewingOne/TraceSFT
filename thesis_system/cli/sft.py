"""Command-line arguments and dispatch for SFT experiments."""

from pathlib import Path

from thesis_system.engine import sft_compare
from thesis_system.engine.sft_compare import GROUPS, TARGETS
from thesis_system.sft import data as sft_data
from thesis_system.sft import operations
from thesis_system.sft import repair as sft_repair
from thesis_system.sft.training import PILOT_MODEL_ID


def register_commands(commands):
    sft = commands.add_parser("sft", help="Prepare, score and compare traceable SFT experiments")
    sub = sft.add_subparsers(dest="sft_action", required=True)
    candidates = sub.add_parser("sources", help="List reviewed public data candidates")
    candidates.add_argument("--scenario", default="英文财报数值问答")
    sub.add_parser("protocols", help="List frozen experiments in this workspace")
    public = sub.add_parser("import-tatqa", help="Import pinned TAT-QA files and freeze an experiment")
    public.add_argument("--source-dir", type=Path, help="Directory with locked upstream JSON files")
    public.add_argument("--train-count", type=int, default=32)
    public.add_argument("--dev-count", type=int, default=12)
    public.add_argument("--test-count", type=int, default=12)
    upload = sub.add_parser("freeze", help="Register uploaded JSONL snapshots and private numeric gold")
    for name in ("train", "dev", "test", "dev-gold", "test-gold"):
        upload.add_argument("--" + name, type=Path, required=True)
    upload.add_argument("--train-gold", type=Path, help="Optional independent training labels for evidence-backed audits")
    upload.add_argument("--source-metadata", type=Path, required=True)
    for command in (public, upload):
        command.add_argument("--scenario", default="英文财报有据数值问答")
        command.add_argument("--target", action="append", choices=TARGETS)
        command.add_argument("--primary-target", choices=TARGETS, default="unit_confusion")
        command.add_argument("--max-non-target-drop", type=float, default=0.05)
        command.add_argument("--judge", default="numeric_only", help="numeric_only or a DeepSeek model ID")
        command.add_argument("--judge-max-tokens", type=int, default=384)
        command.add_argument("--base-model", default=PILOT_MODEL_ID)
        command.add_argument("--revision")
        command.add_argument("--template", default="qwen3")
        command.add_argument("--max-new-tokens", type=int, default=384)
        command.add_argument("--fp32", action="store_true")
    show = sub.add_parser("protocol", help="Show a frozen experiment")
    show.add_argument("protocol_id")
    bundle = sub.add_parser("bundle", help="Export a pinned QLoRA bundle with a frozen evaluation input")
    bundle.add_argument("protocol_id")
    bundle.add_argument("out", type=Path)
    bundle.add_argument("--split", choices=("feedback", "model_test"), default="feedback")
    bundle.add_argument("--dataset-id", help="Use a published training child of the frozen parent")
    bundle.add_argument("--config", type=Path)
    bundle.add_argument("--activation", type=Path, help="Required for final-test bundles")
    score = sub.add_parser("score", help="Verify and score a base or adapter prediction archive")
    score.add_argument("protocol_id")
    score.add_argument("archive", type=Path)
    score.add_argument("--bundle", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--activation", type=Path)
    trace = sub.add_parser("trace", help="Verify adapter, optimizer consumption and training patch provenance")
    trace.add_argument("protocol_id")
    trace.add_argument("archive", type=Path)
    trace.add_argument("--bundle", type=Path, required=True)
    trace.add_argument("--training-archive", type=Path, help="Source archive for an adapter-only generation")
    trace.add_argument("--sample-id")
    trace.add_argument("--out", type=Path)
    diagnose = sub.add_parser("diagnose", help="Trace developer-set errors to actually consumed training samples")
    diagnose.add_argument("protocol_id")
    diagnose.add_argument("report", type=Path)
    diagnose.add_argument("training_archive", type=Path)
    diagnose.add_argument("--bundle", type=Path, required=True)
    diagnose.add_argument("--top-k", type=int, default=8)
    diagnose.add_argument("--out", type=Path, required=True)
    repair = sub.add_parser("plan-repair", help="Rank and audit training repair candidates under one review budget")
    repair.add_argument("protocol_id")
    repair.add_argument("--strategy", choices=GROUPS[2:], required=True)
    repair.add_argument("--budget", type=int, required=True)
    repair.add_argument("--diagnosis", type=Path, required=True)
    repair.add_argument("--out", type=Path, required=True)
    publish = sub.add_parser("publish-repair", help="Publish a reviewed training child snapshot")
    publish.add_argument("protocol_id")
    publish.add_argument("plan", type=Path)
    publish.add_argument("--review", type=Path)
    publish.add_argument("--out", type=Path)
    for name in ("compare", "select"):
        action = sub.add_parser(name, help="Pair four model groups" if name == "compare" else "Lock the models selected on development data")
        for group in GROUPS:
            action.add_argument("--" + group.replace("_", "-"), type=Path, required=True)
        action.add_argument("--out", type=Path, required=True)
        action.add_argument("--general-quality-publication")
        action.add_argument("--diagnosis-publication")
        if name == "compare":
            action.add_argument("--activation", type=Path)
    from thesis_system.cli.experiments import register_experiment_commands

    register_experiment_commands(sub)
    return sub


def run_repair_command(store, protocol, args):
    protocol_id = protocol["protocol_id"]
    if args.sft_action == "diagnose":
        result = sft_repair.diagnose_training(store, protocol_id=protocol_id, report=args.report,
                                             bundle=args.bundle, archive=operations._archive_root(args.training_archive),
                                             top_k=args.top_k)
    elif args.sft_action == "plan-repair":
        result = sft_repair.plan_training_repair(store, protocol_id=protocol_id, diagnosis=args.diagnosis,
                                                strategy=args.strategy, budget=args.budget)
    else:
        result = sft_repair.publish_training_repair(store, protocol_id=protocol_id, plan=args.plan, review=args.review)
    if args.out:
        operations.write_json(args.out, result)
    return {key: value for key, value in result.items() if key not in {"usage", "findings", "reviews", "patches"}}


def run_command(store, args):
    if hasattr(args, "experiment_handler"):
        return args.experiment_handler(store, args)
    action = args.sft_action
    if action == "sources":
        return sft_data.research_sources(args.scenario, cache_dir=store.root / "sft" / "sources")
    if action == "protocols":
        return sft_data.list_protocols(store)
    if action in {"import-tatqa", "freeze"}:
        targets = {name: sft_data.TARGETS[name] for name in args.target} if args.target else None
        options = operations.freeze_options(scenario=args.scenario, targets=targets, primary_target=args.primary_target,
                                 max_non_target_drop=args.max_non_target_drop, judge=args.judge,
                                 judge_max_tokens=args.judge_max_tokens, base_model=args.base_model,
                                 revision=args.revision, template=args.template, max_new_tokens=args.max_new_tokens,
                                 bf16=not args.fp32)
        if action == "import-tatqa":
            return operations.import_public_protocol(store, cache_dir=args.source_dir or store.root / "sft" / "sources",
                                          train_count=args.train_count, dev_count=args.dev_count,
                                          test_count=args.test_count, **options)
        blobs = {key: getattr(args, key).read_bytes() for key in ("train", "dev", "test")}
        blobs.update({key: getattr(args, key) for key in ("dev_gold", "test_gold")})
        if args.train_gold is not None:
            blobs["train_gold"] = args.train_gold
        return operations.freeze_uploads(store, blobs, source=operations.read_json(args.source_metadata), **options)
    if action in {"compare", "select"}:
        reports = {group: operations.read_json(getattr(args, group)) for group in GROUPS}
        activation = operations.read_json(args.activation) if getattr(args, "activation", None) else None
        protocol = sft_data.load_protocol(store, reports["base"]["protocol_id"])
        publications = {group: getattr(args, group + "_publication") for group in GROUPS[2:]}
        if action == "compare":
            if reports["base"]["split"] == "model_test":
                operations.verify_activation(store, protocol["protocol_id"], activation)
            result = sft_compare.compare_reports(reports, activation=activation)
            result["training_evidence"] = operations.comparison_training_evidence(
                store, protocol, reports, selection=activation if result["split"] == "model_test" else None,
                publications=publications,
            )
        else:
            evidence = operations.comparison_training_evidence(store, protocol, reports, publications=publications)
            result = sft_compare.select_models(reports, protocol, evidence)
            operations.write_json(operations._selection_path(store, protocol["protocol_id"]), result, immutable=True)
        operations.write_json(args.out, result)
        return {key: value for key, value in result.items() if key != "items"}

    protocol = sft_data.load_protocol(store, args.protocol_id)
    if action == "protocol":
        return protocol
    activation = operations.read_json(args.activation) if getattr(args, "activation", None) else None
    if action == "bundle":
        return operations.export_protocol_bundle(store, protocol, args.out, split=args.split, dataset_id=args.dataset_id,
                                      config=args.config, activation=activation)
    if action == "score":
        result = operations.score_saved_archive(store, protocol, args.bundle, args.archive, activation=activation)
        operations.write_json(args.out, result)
        return {key: value for key, value in result.items() if key != "items"}
    if action == "trace":
        result = operations.trace_archive(store, protocol, args.bundle, args.archive, sample_id=args.sample_id,
                               training_archive=args.training_archive)
        if args.out:
            operations.write_json(args.out, result)
        return result if not args.out else {key: value for key, value in result.items() if key != "consumption"}
    return run_repair_command(store, protocol, args)
