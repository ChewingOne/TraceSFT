"""Run a locked single-GPU SFT pilot on AutoDL Container Pro."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path, PurePosixPath
from uuid import uuid4

from thesis_system import PROJECT_ROOT
from thesis_system.cloud.provider import APIError, AutoDLError, AutoDLPro, SSH, STOPPED


SHARED_MOUNT = "/root/autodl-fs"
INSTANCE_STORAGE = "/root/autodl-tmp"
TASK_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
PRO_ID = re.compile(r"pro-[A-Za-z0-9]{4,40}")
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
SAFE_CLOUD_PATH = re.compile(r"/root/autodl-(?:fs|tmp)(?:/[A-Za-z0-9][A-Za-z0-9._-]*)+")
PYTHON_PATH = re.compile(r"/[A-Za-z0-9._/-]+")
CAPACITY_CODES = {"InsufficientGPU", "InsufficientResources", "GPUOutOfStock", "NoAvailableMachine"}
BOOTING = {"creating", "starting", "booting", "init", "initializing", "scheduling", "deploying", "pending"}
# The standalone GPU package uses the original flat import paths. Copy the
# actual implementations so its reported source hashes match the local files.
RUNNER_FILES = (
    "engine/__init__.py",
    "storage/attempt_history.py",
    "engine/contracts.py",
    "engine/inference.py",
    "sft_runner.py",
    "storage/store.py",
    "sft/training.py",
)
RUNNER_MODULES = tuple(Path(source).stem for source in RUNNER_FILES)
REPORTED_RUNNER_SOURCES = ("contracts.py", "inference.py", "sft_runner.py", "training.py")


def file_hash(path):
    with path.open("rb") as handle:
        return sha256_stream(handle)


def sha256_stream(handle):
    result = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise AutoDLError(f"无法读取 JSON 文件 {path}。") from exc


def _write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_config(path):
    path = Path(path).resolve()
    raw = _read_json(path)
    required = {"task_id", "bundle_dir", "evaluation_inputs", "split", "region", "gpu_specs", "image_uuid",
                "min_cuda_version", "remote_python", "max_hourly_cny", "max_open_minutes", "max_total_cny"}
    defaults = {"state_dir": ".thesis/autodl", "persistent_root": f"{SHARED_MOUNT}/thesis-sft",
                "system_disk_expand_gb": 0, "min_gpu_memory_mib": 22000, "min_free_disk_gib": 32,
                "instance_uuid": None, "max_new_tokens": 384, "base_only": False, "adapter_run": None}
    optional_paths = {"ssh_identity_file", "bootstrap_script"}
    optional = optional_paths | {"stop_after_first_step"}
    if not isinstance(raw, dict) or required - raw.keys() or raw.keys() - required - defaults.keys() - optional:
        raise AutoDLError("AutoDL 配置缺少必填字段或包含未知字段。")
    config = {**defaults, **raw}
    if type(config["base_only"]) is not bool:
        raise AutoDLError("base_only 需要布尔值。")
    if config["base_only"] and config["adapter_run"] is not None:
        raise AutoDLError("基座推理与已有适配器推理必须分别提交。")
    stop_after_first_step = config.pop("stop_after_first_step", False)
    if type(stop_after_first_step) is not bool:
        raise AutoDLError("stop_after_first_step 需要布尔值。")
    if stop_after_first_step:
        if config["base_only"] or config["adapter_run"] is not None:
            raise AutoDLError("首步停止仅适用于训练。")
        config["stop_after_first_step"] = True
    for field, pattern in {"task_id": TASK_NAME, "split": SLUG, "region": SLUG, "image_uuid": SLUG,
                           "persistent_root": SAFE_CLOUD_PATH, "remote_python": PYTHON_PATH}.items():
        value = config[field]
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise AutoDLError(f"AutoDL 配置 {field} 格式无效。")
    if ".." in PurePosixPath(config["remote_python"]).parts or not config["image_uuid"].startswith(("image-", "base-image-")):
        raise AutoDLError("AutoDL 镜像 UUID 或 Python 路径无效。")
    if config["instance_uuid"] is not None and (not isinstance(config["instance_uuid"], str)
            or PRO_ID.fullmatch(config["instance_uuid"]) is None):
        raise AutoDLError("已有实例需要提供 Pro 实例 UUID。")
    specs = config["gpu_specs"]
    if (not isinstance(specs, list) or not specs or not all(isinstance(spec, str) and SLUG.fullmatch(spec) for spec in specs)
            or len(set(specs)) != len(specs)):
        raise AutoDLError("gpu_specs 需要非空且无重复的官方规格 ID 列表。")
    for field, bounds in {"min_cuda_version": (100, 200), "system_disk_expand_gb": (0, 500),
                          "min_gpu_memory_mib": (1, 512000), "min_free_disk_gib": (1, 20000),
                          "max_new_tokens": (1, 8192)}.items():
        if type(config[field]) is not int or not bounds[0] <= config[field] <= bounds[1]:
            raise AutoDLError(f"AutoDL 配置 {field} 超出允许范围。")
    for field in ("max_hourly_cny", "max_open_minutes", "max_total_cny"):
        if not _positive_number(config[field]):
            raise AutoDLError(f"AutoDL 配置 {field} 需要有限的正数。")
    limit = min(config["max_open_minutes"] * 60, config["max_total_cny"] / config["max_hourly_cny"] * 3600)
    if not 60 <= limit <= 86400 * 7:
        raise AutoDLError("按最高小时价和费用预算计算的单次开机限时须在 1 分钟至 7 天之间。")
    config["limit_seconds"] = math.floor(limit)
    fields = ("bundle_dir", "evaluation_inputs", "state_dir", *(raw.keys() & optional_paths))
    if config["adapter_run"] is not None:
        fields += ("adapter_run",)
    for field in fields:
        if not isinstance(config[field], str) or not config[field].strip():
            raise AutoDLError(f"AutoDL 配置 {field} 需要路径。")
        config[field] = str((path.parent / config[field]).resolve())
    for field in raw.keys() & optional_paths:
        if not Path(config[field]).is_file():
            raise AutoDLError(f"AutoDL 配置 {field} 文件不存在。")
    if config.get("bootstrap_script"):
        config["bootstrap_script_sha256"] = file_hash(Path(config["bootstrap_script"]))
    return config


class Controller:
    def __init__(self, config, *, api=None, ssh_factory=None, clock=time.time, sleep=time.sleep):
        self.config = config
        self.directory = Path(config["state_dir"]) / config["task_id"]
        self.path = self.directory / "task.json"
        self.stop_after_first_step = config.get("stop_after_first_step", False)
        self.archive_dir = self.directory / ("first-step-artifacts" if self.stop_after_first_step else "archive")
        self.archive_key = "first_step_archive" if self.stop_after_first_step else "archive"
        self.success_phase = "first_step_stopped" if self.stop_after_first_step else "completed"
        self.cloud_path = f"{config['persistent_root']}/{config['task_id']}"
        self.instance_name = "thesis-sft-" + config["task_id"]
        self._api = api
        self.ssh_factory = ssh_factory or (
            lambda snapshot: SSH(snapshot, identity_file=config.get("ssh_identity_file"))
        )
        self.clock = clock
        self.sleep = sleep
        self.state = None

    @property
    def api(self):
        if self._api is None:
            self._api = AutoDLPro()
        return self._api

    @contextmanager
    def lock(self):
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (self.directory / "task.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AutoDLError("同一 AutoDL 任务已由另一个控制器持有。") from None
            self.state = self._load()
            yield

    def _load(self):
        if not self.path.exists():
            return None
        state = _read_json(self.path)
        if not isinstance(state, dict) or state.get("config") != self.config:
            raise AutoDLError("任务配置已变化，请恢复原配置或使用新 task_id。")
        return state

    @contextmanager
    def _instance_lock(self):
        uuid = self.config["instance_uuid"] or (self.state or {}).get("instance_uuid")
        if uuid is None:
            yield
            return
        lock_path = self.directory.parent / f".instance-{uuid}.lock"
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AutoDLError("指定 Pro 实例正在由同一工作区内的其他任务使用。") from None
            yield

    def _save(self, phase=None, **updates):
        if phase is not None and self.state.get("phase") != phase:
            self.state["phase"] = phase
            self.state["events"].append({"phase": phase, "at": int(self.clock())})
        self.state.update(updates)
        _write_json(self.path, self.state)

    def status(self, *, live=False):
        state = self._load()
        if state is None:
            return {"phase": "configured", "instance_name_prefix": self.instance_name, "cloud_path": self.cloud_path,
                    "compute_limit_seconds": self.config["limit_seconds"], "config": self.config}
        uuid = state.get("instance_uuid")
        if live and uuid and state["phase"] != "released":
            result = {**state, "live_instance_status": self.api.status(uuid)}
            if state.get("saved_image_uuid"):
                image = next((row for row in self.api.images() if row.get("image_uuid") == state["saved_image_uuid"]), {})
                result["live_image_status"] = image.get("status")
            return result
        if live and state["phase"] == "creating":
            matches = [row for row in self.api.instances() if row.get("name") == state["instance_name"]]
            return {**state, "live_matching_instances": [{key: row.get(key) for key in ("uuid", "status", "gpu_spec_uuid")}
                                                        for row in matches]}
        return state

    def _inputs(self):
        from thesis_system.engine.contracts import read_dataset
        from thesis_system.sft_runner import SUPPORTED_TEMPLATES, check_evaluation_isolation
        from thesis_system.sft.training import read_training_bundle, verify_evaluation_plan, verify_training_artifacts

        bundle = Path(self.config["bundle_dir"])
        eval_path = Path(self.config["evaluation_inputs"])
        split = self.config["split"]
        adapter_path = self.config["adapter_run"]
        mode = "base" if self.config["base_only"] else "adapter_eval" if adapter_path is not None else "train"
        data = read_training_bundle(bundle)
        plan = data["plan"]
        if plan["template"] not in SUPPORTED_TEMPLATES:
            raise AutoDLError("AutoDL 运行需要可追溯 runner 支持的模板。")
        selected = [row for row in read_dataset(eval_path, "eval_input") if row["split"] == split]
        if not selected:
            raise AutoDLError("AutoDL 评测输入未包含所选切分。")
        check_evaluation_isolation(selected, data)
        source = None
        if adapter_path is not None:
            adapter_path = Path(adapter_path)
            adapter = verify_training_artifacts(bundle, adapter_path)
            if adapter["mode"] != "train":
                raise AutoDLError("适配器推理需要有优化器更新证据的原始训练归档。")
            source = {"run_id": adapter["run_id"], "artifact_manifest_sha256": file_hash(adapter_path / "artifact_manifest.json")}
        try:
            eval_plan = verify_evaluation_plan(bundle / "evaluation_plan.json", selected, data,
                                               self.config["max_new_tokens"], mode=mode,
                                               training_manifest_sha256=source["artifact_manifest_sha256"] if source else None)
        except (ValueError, AttributeError, TypeError) as exc:
            raise AutoDLError(f"AutoDL 评测计划校验失败（{exc}）。") from exc
        return bundle, plan, selected, source, eval_plan

    def check(self):
        from thesis_system.engine.contracts import digest

        status = self.status()
        if status["phase"] != "configured":
            return status
        _, plan, selected, source, eval_plan = self._inputs()
        return {**status, "bundle_sha256": plan["bundle_sha256"], "dataset_id": plan["dataset_id"],
                "evaluation_snapshot_sha256": digest(selected), "prediction_count": len(selected),
                "training_source": source, "evaluation_plan": eval_plan}

    def _prepare(self):
        from thesis_system.engine.contracts import canonical_json, digest
        from thesis_system.sft.training import read_training_bundle, verify_training_artifacts

        bundle, plan, selected, source, eval_plan = self._inputs()
        locked = self.directory / "locked-input"
        package_root = PROJECT_ROOT / "thesis_system"
        with tempfile.TemporaryDirectory(dir=self.directory) as name:
            staged = Path(name) / "input"
            (staged / "bundle").mkdir(parents=True)
            (staged / "thesis_system").mkdir()
            for file in sorted({"training_plan.json", *plan["files"]}):
                shutil.copyfile(bundle / file, staged / "bundle" / file)
            if eval_plan is not None:
                _write_json(staged / "bundle" / "evaluation_plan.json", eval_plan)
            for relative in RUNNER_FILES:
                source_file = package_root / relative
                shutil.copyfile(source_file, staged / "thesis_system" / source_file.name)
            if read_training_bundle(staged / "bundle")["plan"]["bundle_sha256"] != plan["bundle_sha256"]:
                raise AutoDLError("训练包在准备过程中发生变化。")
            (staged / "evaluation.jsonl").write_text("".join(canonical_json(row) + "\n" for row in selected), encoding="utf-8")
            if source is not None:
                adapter = staged / "adapter-source"
                shutil.copytree(self.config["adapter_run"], adapter, symlinks=True)
                verified = verify_training_artifacts(staged / "bundle", adapter)
                if (verified["run_id"] != source["run_id"]
                        or file_hash(adapter / "artifact_manifest.json") != source["artifact_manifest_sha256"]):
                    raise AutoDLError("适配器训练归档在准备过程中发生变化。")
            if locked.exists():
                shutil.rmtree(locked)
            staged.replace(locked)

        members = {str(item.relative_to(locked)): item for item in locked.rglob("*") if item.is_file()}
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as handle:
            staged = Path(handle.name)
        try:
            with tarfile.open(staged, "w", format=tarfile.PAX_FORMAT) as archive:
                for relative, input_path in sorted(members.items()):
                    entry = tarfile.TarInfo(relative)
                    entry.size = input_path.stat().st_size
                    with input_path.open("rb") as data:
                        archive.addfile(entry, data)
            local_packet = self.directory / "input.tar"
            staged.replace(local_packet)
        finally:
            staged.unlink(missing_ok=True)
        owner = uuid4().hex
        self.state = {"schema_version": 1, "config": self.config, "instance_name": f"{self.instance_name}-{owner[:10]}",
                      "cloud_path": self.cloud_path, "cloud_owner": owner,
                      "input_archive_sha256": file_hash(local_packet), "events": [],
                      "dataset_id": plan["dataset_id"], "snapshot_sha256": plan["snapshot_sha256"],
                      "bundle_sha256": plan["bundle_sha256"], "evaluation_snapshot_sha256": digest(selected),
                      "evaluation_input_sha256": file_hash(locked / "evaluation.jsonl"),
                      "runner_sources_sha256": {name: file_hash(locked / "thesis_system" / name)
                                                for name in REPORTED_RUNNER_SOURCES},
                      "expected_prediction_count": len(selected), "training_source": source,
                      "evaluation_plan": eval_plan}
        self._save("prepared")

    def _matching_instance(self):
        rows = [row for row in self.api.instances() if row.get("name") == self.state["instance_name"]]
        if len(rows) > 1:
            raise AutoDLError("AutoDL 发现多个同名实例，请在控制台核对后再继续。")
        if not rows:
            return None
        row = rows[0]
        self._verify_instance(row, self.state.get("gpu_spec"))
        return row

    @staticmethod
    def _verify_instance(row, gpu_spec):
        uuid = row.get("uuid")
        if (not isinstance(uuid, str) or not PRO_ID.fullmatch(uuid) or row.get("gpu_spec_uuid") != gpu_spec
                or row.get("charge_type") != "payg" or row.get("req_gpu_amount") != 1):
            raise AutoDLError("无法确认实例的 UUID、规格、单卡或按量计费属性。")

    def _watchdog(self):
        marker = self._watchdog_marker()
        deadline = self.state["stop_by"]
        limit = self.config["limit_seconds"]
        script = f'''
remaining=$(({deadline} - $(date +%s)))
[ "$remaining" -gt 0 ] || remaining=0
[ "$remaining" -le {limit} ] || remaining={limit}
printf '%s %s\\n' "$$" {deadline} > {marker}
sleep "$remaining"
/usr/bin/shutdown
'''
        command = f"nohup {shlex.join(['/bin/sh', '-c', script])} </dev/null >{marker}.log 2>&1 &"
        key_path = self.config.get("ssh_identity_file")
        if key_path:
            try:
                public = subprocess.check_output(
                    ["ssh-keygen", "-y", "-P", "", "-f", key_path], text=True, timeout=10, stderr=subprocess.DEVNULL,
                ).strip()
            except (OSError, subprocess.SubprocessError) as exc:
                raise AutoDLError("任务 SSH 私钥需要可由 ssh-keygen 读取，且可无交互使用。") from exc
            if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/=]+(?: [^\r\n]*)?", public):
                raise AutoDLError("任务 SSH 私钥须为 Ed25519 格式。")
            entry = shlex.quote(" ".join(public.split()[:2]))
            command += (
                f"\numask 077\nmkdir -p /root/.ssh\ntouch /root/.ssh/authorized_keys\n"
                f"grep -Fxq {entry} /root/.ssh/authorized_keys || "
                f"printf '%s\\n' {entry} >> /root/.ssh/authorized_keys"
            )
        return command

    def _watchdog_marker(self):
        return f"/tmp/{self.state['instance_name']}.watchdog"

    def _mark_request(self, phase, spec, **updates):
        now = int(self.clock())
        self._save(phase, gpu_spec=spec, requested_at=now, stop_by=now + self.config["limit_seconds"], **updates)

    def _reconcile_create(self):
        for _ in range(4):
            row = self._matching_instance()
            if row is not None:
                self._save("booting", instance_uuid=row["uuid"])
                return row["uuid"]
            self.sleep(4)
        raise AutoDLError("创建结果尚未确认。控制器保留任务名并禁止重复创建，请在控制台核对或继续查询。")

    def _obtain_instance(self):
        if self.state["phase"] == "creating":
            return self._reconcile_create()
        if self.state.get("instance_uuid"):
            return self.state["instance_uuid"]
        reuse = self.config["instance_uuid"]
        specs = self.config["gpu_specs"]
        if reuse:
            row = next((row for row in self.api.instances() if row.get("uuid") == reuse), None)
            if row is None or row.get("status") not in STOPPED or row.get("gpu_spec_uuid") not in specs:
                raise AutoDLError("已有实例需要位于当前账号、处于已关机状态并满足 GPU 规格限制。")
            self._verify_instance(row, row["gpu_spec_uuid"])
            self._mark_request("powering_on", row["gpu_spec_uuid"], instance_uuid=reuse)
            try:
                self.api.power_on(reuse, self._watchdog())
            except APIError as exc:
                if not exc.ambiguous:
                    raise
            self._save("booting")
            return reuse
        if any(row.get("name") == self.state["instance_name"] for row in self.api.instances()):
            raise AutoDLError("同名实例存在，无法确认由本地任务创建。请先核对任务名。")
        for spec in specs:
            self._mark_request("creating", spec)
            try:
                region = self.config["region"]
                placement = {} if region == "auto" else {"data_center_list": [region]}
                uuid = self.api.create(**placement, req_gpu_amount=1,
                    expand_system_disk_by_gb=self.config["system_disk_expand_gb"], gpu_spec_uuid=spec,
                    image_uuid=self.config["image_uuid"], cuda_v_from=self.config["min_cuda_version"],
                    instance_name=self.state["instance_name"], start_command=self._watchdog())
            except APIError as exc:
                if exc.ambiguous:
                    self._save(last_api_code=exc.code)
                    return self._reconcile_create()
                self._save("create_rejected", last_api_code=exc.code)
                if exc.code not in CAPACITY_CODES:
                    raise
                continue
            if not isinstance(uuid, str) or PRO_ID.fullmatch(uuid) is None:
                return self._reconcile_create()
            self._save("booting", instance_uuid=uuid)
            return uuid
        raise AutoDLError("AutoDL 已拒绝允许列表中的所有 GPU 规格。")

    def _remaining(self):
        return max(0, math.floor(self.state["stop_by"] - self.clock()))

    def _wait_running(self, uuid):
        while self._remaining():
            status = self.api.status(uuid)
            if status == "running":
                return
            if status.lower() not in BOOTING and not (self.state["phase"] in {"booting", "powering_on"}
                    and self.clock() - self.state["requested_at"] < 45):
                raise AutoDLError(f"AutoDL 实例当前状态为 {status}，训练无法继续。")
            self.sleep(min(5, self._remaining()))
        raise AutoDLError("实例等待期间已达到开机时间上限。")

    def _price_and_ssh(self, uuid):
        snapshot = self.api.snapshot(uuid)
        price = snapshot.get("payg_price")
        if type(price) is not int or price <= 0:
            raise AutoDLError("无法从 AutoDL 快照确认折后按量价格。")
        hourly = price / 1000
        self._save(snapshot={"payg_price_raw": price, "compute_cny_per_hour": hourly,
                             "gpu_alias": snapshot.get("snapshot_gpu_alias_name"),
                             "region_sign": snapshot.get("region_sign")})
        if hourly > self.config["max_hourly_cny"]:
            raise AutoDLError("AutoDL 实际小时价超过任务上限。")
        return self.ssh_factory(snapshot)

    def _preflight(self, ssh):
        marker = self._watchdog_marker()
        remote_python = shlex.quote(self.config["remote_python"])
        wd = shlex.quote(self.cloud_path)
        owner = self.state["cloud_owner"]
        mount_check = (f"mountpoint -q {SHARED_MOUNT}" if self.cloud_path.startswith(SHARED_MOUNT + "/")
                       else f"mkdir -p {INSTANCE_STORAGE}")
        python_check = ":" if self.config.get("bootstrap_script") else f"[ -x {remote_python} ]"
        preflight = f'''
set -eu
umask 077
export LC_ALL=C
{mount_check}
[ -x /usr/bin/shutdown ]
read pid deadline < {marker}
[ "$deadline" = {self.state['stop_by']} ]
kill -0 "$pid"
mkdir -p {wd}
if [ ! -e {wd}/owner ]; then
    [ -z "$(ls -A {wd})" ]
    (set -C; printf '%s\\n' {owner} > {wd}/owner) || :
fi
[ "$(cat {wd}/owner)" = {owner} ]
{python_check}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
nvidia-smi | awk 'match($0,/CUDA Version: [0-9][0-9.]+/) {{print substr($0,RSTART+14,RLENGTH-14); exit}}'
df -Pm {wd} | awk 'NR==2 {{print $4}}'
'''
        last = None
        for _ in range(5):
            try:
                lines = ssh.command(preflight, "核验共享挂载、关机兜底和 CUDA",
                                    timeout=min(18, max(2, self._remaining()))).splitlines()
                if len(lines) != 3:
                    raise AutoDLError("远端预检要求单张 NVIDIA GPU。")
                name, memory, driver = [part.strip() for part in lines[0].split(",")]
                cuda_major, cuda_minor = map(int, lines[1].split("."))
                mem_mib, disk_mib = int(memory), int(lines[2])
            except (AutoDLError, ValueError) as exc:
                last = exc
                if self._remaining() <= 10:
                    break
                self.sleep(4)
                continue
            self._save("verified", hardware={"gpu_name": name, "gpu_memory_mib": mem_mib,
                                              "driver_version": driver, "cuda_supported": lines[1], "shared_free_mib": disk_mib})
            if (mem_mib < self.config["min_gpu_memory_mib"] or disk_mib < self.config["min_free_disk_gib"] * 1024
                    or (cuda_major, cuda_minor) < divmod(self.config["min_cuda_version"], 10)):
                raise AutoDLError("GPU 显存、CUDA 驱动或共享盘可用空间低于任务下限。")
            if self.config.get("bootstrap_script"):
                self._bootstrap(ssh, wd, remote_python)
            return
        raise AutoDLError("实例预检失败。请核对共享盘挂载、远端 Python、SSH 和关机兜底。") from last

    def _bootstrap(self, ssh, wd, remote_python):
        cloud = self.cloud_path
        script = Path(self.config["bootstrap_script"])
        checksum = self.config["bootstrap_script_sha256"]
        if file_hash(script) != checksum:
            raise AutoDLError("远端依赖安装脚本指纹已变化。")
        status_command = f"cd {wd} && if [ -f bootstrap.exit ]; then cat bootstrap.exit; elif [ -d bootstrap.started ]; then echo running; else echo empty; fi"
        def status():
            return ssh.command(status_command, "查询远端依赖安装", timeout=min(15, max(2, self._remaining())))

        phase = status()
        if phase == "empty":
            ssh.upload(script, f"{cloud}/bootstrap.sh", timeout=min(30, max(2, self._remaining())))
            job = shlex.join(["/bin/bash", "bootstrap.sh", cloud, self.config["remote_python"]])
            wrapper = shlex.join(["/bin/sh", "-c", job + "\nrc=$?\nprintf '%s\\n' \"$rc\" > bootstrap.exit.tmp\nmv bootstrap.exit.tmp bootstrap.exit"])
            launch = f'''
set -eu
umask 077
cd {wd}
printf '%s  bootstrap.sh\\n' {checksum} | sha256sum -c -
if mkdir bootstrap.started 2>/dev/null; then
    nohup {wrapper} </dev/null > bootstrap.log 2>&1 &
fi
'''
            ssh.command(launch, "启动远端依赖安装")
        self._save("bootstrapping")
        while self._remaining():
            phase = status()
            if phase == "0":
                ssh.command(f"test -x {remote_python}", "核验已准备的远端 Python")
                self._save("verified", bootstrapped=True)
                return
            if phase != "running":
                raise AutoDLError(f"远端依赖安装未完成。日志保存在 {cloud}/bootstrap.log。")
            self.sleep(min(8, self._remaining()))
        raise AutoDLError("远端依赖安装达到单次开机时间上限。")

    def _remote_status(self, ssh):
        cloud = shlex.quote(self.cloud_path)
        script = f'''
if [ -f {cloud}/exit_code ]; then
    cat {cloud}/exit_code
elif [ -f {cloud}/runner.pid ] && kill -0 "$(cat {cloud}/runner.pid)" 2>/dev/null; then
    echo running
elif [ -d {cloud}/started ]; then
    echo interrupted
else
    echo empty
fi
'''
        return ssh.command(script, "查询远端训练进程", timeout=min(20, max(2, self._remaining())))

    def _launch(self, ssh):
        cloud = shlex.quote(self.cloud_path)
        packet_hash = self.state["input_archive_sha256"]
        local_packet = self.directory / "input.tar"
        if file_hash(local_packet) != packet_hash:
            raise AutoDLError("本地训练任务归档散列已变化。")
        existing = ssh.command(f"if [ -f {cloud}/input/.sha256 ]; then cat {cloud}/input/.sha256; fi", "核对远端输入")
        if existing and existing != packet_hash:
            raise AutoDLError("云端任务目录已存在不同训练输入。")
        if not existing:
            ssh.upload(local_packet, f"{self.cloud_path}/.input.tar", timeout=min(600, max(2, self._remaining())))
            unpack = f'''
set -eu
umask 077
cd {cloud}
printf '%s  .input.tar\\n' {packet_hash} | sha256sum -c -
[ ! -e input ]
rm -rf .unpacking
mkdir .unpacking
tar -xf .input.tar -C .unpacking
printf '%s\\n' {packet_hash} > .unpacking/.sha256
mv .unpacking input
rm .input.tar
'''
            ssh.command(unpack, "校验并解包训练输入", timeout=min(120, max(2, self._remaining())))
        args = [self.config["remote_python"], "-m", "thesis_system.sft_runner",
                "--bundle", "bundle", "--output", "../output", "--evaluation", "evaluation.jsonl",
                "--max-new-tokens", str(self.config["max_new_tokens"])]
        if self.config["base_only"]:
            args.append("--base-only")
        elif self.config["adapter_run"] is not None:
            args.extend(["--adapter-run", "adapter-source"])
        elif self.stop_after_first_step:
            args.append("--stop-after-first-step")
        command = shlex.join(args)
        cache = shlex.quote(f"{self.config['persistent_root']}/hf-cache")
        job = f'''
cd input || exit 1
export HF_HOME={cache}
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
{command}
status=$?
printf '%s\\n' "$status" > ../.exit_code.tmp
mv ../.exit_code.tmp ../exit_code
'''
        launch = f'''
set -eu
umask 077
cd {cloud}
if mkdir started 2>/dev/null; then
    nohup {shlex.join(['/bin/sh', '-c', job])} </dev/null > runner.log 2>&1 &
    printf '%s\\n' "$!" > runner.pid
fi
'''
        self._save(launch_requested=True)
        try:
            ssh.command(launch, "启动脱离 SSH 的训练进程")
        except AutoDLError:
            if self._remote_status(ssh) == "empty":
                raise
        self._save("training")

    def _wait_job(self, ssh):
        consecutive_errors = 0
        interval = 1 if self.stop_after_first_step else 8
        while self._remaining():
            try:
                status = self._remote_status(ssh)
            except AutoDLError:
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    raise
            else:
                consecutive_errors = 0
                if re.fullmatch(r"[0-9]{1,3}", status):
                    return int(status)
                if status != "running":
                    raise AutoDLError("云端训练进程中断且缺少已归档的退出码。")
            self.sleep(min(interval, self._remaining()))
        raise AutoDLError("远端训练达到单次开机时间或预算上限。")

    def _verify_archive(self, directory):
        from thesis_system.engine.contracts import digest
        from thesis_system.sft_runner import verify_first_training_step
        from thesis_system.sft.training import verify_training_artifacts

        locked = self.directory / "locked-input"
        output = directory / "output"
        if (not (directory / "runner.log").is_file() or (directory / "exit_code").read_text().strip() != "0"
                or file_hash(locked / "evaluation.jsonl") != self.state["evaluation_input_sha256"]):
            raise AutoDLError("归档缺少训练日志、成功退出记录或冻结输入的散列不同。")
        if self.stop_after_first_step:
            try:
                run = verify_first_training_step(locked / "bundle", output)
                if (run["bundle_sha256"] != self.state["bundle_sha256"]
                        or run["environment"]["sources_sha256"] != self.state["runner_sources_sha256"]):
                    raise ValueError("首步训练证据与锁定训练包或运行代码不同。")
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                raise AutoDLError("首步训练证据未通过归档校验。") from exc
            return {"artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
                    "runner_log_sha256": file_hash(directory / "runner.log"), "optimizer_steps": run["optimizer_steps"],
                    "supervised_tokens": run["supervised_tokens"], "stop_reason": run["stop_reason"]}
        try:
            run = verify_training_artifacts(locked / "bundle", output, evaluation=locked / "evaluation.jsonl",
                                            base_only=self.config["base_only"])
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            raise AutoDLError("运行证据、适配器或逐题回答未通过归档校验。") from exc
        info = run["evaluation"]
        source = self.state["training_source"]
        expected_mode = "base" if self.config["base_only"] else "adapter_eval" if source is not None else "train"
        if (run["bundle_sha256"] != self.state["bundle_sha256"] or info["record_count"] != self.state["expected_prediction_count"]
                or info["settings"]["max_new_tokens"] != self.config["max_new_tokens"] or run["mode"] != expected_mode
                or run.get("environment", {}).get("sources_sha256") != self.state["runner_sources_sha256"]
                or (source is not None and any(run["training_source"].get(key) != value for key, value in source.items()))):
            raise AutoDLError("运行归档与锁定训练包、代码、生成设置或覆盖数量不同。")
        eval_plan = self.state["evaluation_plan"]
        if eval_plan is not None and (info.get("plan_sha256") != digest(eval_plan)
                or any(info.get(key) != eval_plan.get(key) for key in ("protocol_id", "activation_id"))):
            raise AutoDLError("运行归档缺少与冻结评测计划一致的协议及锁定记录。")
        return {"artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
                "runner_log_sha256": file_hash(directory / "runner.log"), "optimizer_steps": run["optimizer_steps"],
                "supervised_tokens": run["supervised_tokens"], "prediction_count": info["record_count"],
                "prediction_failures": info["failed"]}

    def _collect(self, ssh, successful):
        final = self.archive_dir if successful else self.directory / "failed-artifacts"
        if final.exists():
            if successful:
                self._save("archived", **{self.archive_key: self._verify_archive(final)})
            else:
                self._save(failed_archive=self._verify_failed_archive(final))
            return
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            staging = Path(temp)
            tar = staging / "results.tar"
            output = staging / "extracted"
            output.mkdir()
            limit = 15 if self.stop_after_first_step else 600
            ssh.download_archive(self.cloud_path, tar, timeout=min(limit, max(2, self._remaining())), successful=successful)
            with tarfile.open(tar, "r:") as archive:
                members = archive.getmembers()
                names = [PurePosixPath(item.name) for item in members]
                for item, name in zip(members, names):
                    if (name.is_absolute() or ".." in name.parts or not name.parts or name.parts[0] not in {"runner.log", "exit_code", "output"}
                            or not (item.isfile() or item.isdir())):
                        raise AutoDLError("训练归档包含无效路径或文件类型。")
                if len(set(names)) != len(names):
                    raise AutoDLError("训练归档包含重复文件路径。")
                archive.extractall(output, members=members, filter="data")
            evidence = self._verify_archive(output) if successful else self._verify_failed_archive(output)
            output.replace(final)
        if successful:
            self._save("archived", **{self.archive_key: evidence})
        else:
            self._save(failed_archive=evidence)

    def _verify_failed_archive(self, directory):
        exit_code = (directory / "exit_code").read_text(encoding="ascii").strip()
        if (not re.fullmatch(r"[1-9][0-9]{0,2}", exit_code) or int(exit_code) > 255
                or int(exit_code) != self.state.get("remote_exit_code")):
            raise AutoDLError("失败归档中的退出码与控制器记录不同。")
        paths = {item.relative_to(directory).as_posix(): item for item in directory.rglob("*")
                 if item.is_file() or item.is_symlink()}
        if "runner.log" not in paths or any(item.is_symlink() for item in paths.values()):
            raise AutoDLError("失败归档缺少日志或含符号链接。")
        return {"exit_code": int(exit_code), "sha256": {name: file_hash(path) for name, path in sorted(paths.items())}}

    def _shutdown(self, uuid):
        if self.state.get("shutdown_status") == "confirmed":
            return
        try:
            self._save("shutting_down", shutdown_status="pending")
        except OSError:
            # A full or disconnected local disk still permits sending power_off.
            pass
        stop_confirmed = False
        last = None
        for attempt in range(8):
            try:
                status = self.api.status(uuid)
                if status in STOPPED:
                    stop_confirmed = True
                    break
            except APIError as exc:
                last = exc
            if attempt in {0, 3, 6}:
                try:
                    self.api.power_off(uuid)
                except APIError as exc:
                    last = exc
            self.sleep(5)
        if not stop_confirmed:
            self._save("shutdown_unconfirmed", shutdown_status="unconfirmed")
            raise AutoDLError(f"无法确认 {uuid} 已关机。请检查控制台，远端限时关机任务仍可生效。") from last
        now = int(self.clock())
        elapsed = max(0, now - self.state["requested_at"])
        hourly = self.state.get("snapshot", {}).get("compute_cny_per_hour")
        self._save(shutdown_status="confirmed", stopped_at=now, observed_open_window_seconds=elapsed,
                   estimated_compute_cny=round(elapsed * hourly / 3600, 4) if hourly is not None else None)

    def run(self):
        with self.lock(), self._instance_lock():
            if self.state is None:
                self._prepare()
            if self.state["phase"] == self.success_phase:
                if self._verify_archive(self.archive_dir) != self.state[self.archive_key]:
                    raise AutoDLError("本地归档与先前记录的校验值不符。")
                return self.state
            if self.state["phase"] in {"released", "failed", "stopped"}:
                return self.state
            try:
                uuid = self._obtain_instance()
                if self.state.get("shutdown_status") in {"pending", "unconfirmed"} and not self.archive_dir.is_dir():
                    self._shutdown(uuid)
                    self._save("stopped")
                    return self.state
                if self.archive_dir.is_dir():
                    archive = self._verify_archive(self.archive_dir)
                    self._save("archived", **{self.archive_key: archive})
                else:
                    self._wait_running(uuid)
                    ssh = self._price_and_ssh(uuid)
                    self._preflight(ssh)
                    remote_status = self._remote_status(ssh)
                    if remote_status == "empty":
                        self._launch(ssh)
                    exit_code = self._wait_job(ssh)
                    self._save("collecting", remote_exit_code=exit_code)
                    self._collect(ssh, successful=exit_code == 0)
                    if exit_code:
                        raise AutoDLError(f"训练进程以状态 {exit_code} 退出，日志位于 {self.directory / 'failed-artifacts'}。")
                self._shutdown(uuid)
            except KeyboardInterrupt:
                self._save(interrupted_at=int(self.clock()))
                raise
            except Exception as exc:
                uuid = self.state.get("instance_uuid")
                try:
                    self._save(error=str(exc))
                finally:
                    if uuid and self.state["phase"] != "shutdown_unconfirmed":
                        self._shutdown(uuid)
                        self._save("failed")
                if isinstance(exc, tarfile.TarError):
                    raise AutoDLError("无法读取远端训练归档。") from exc
                raise
            self._save(self.success_phase)
            return self.state

    def stop(self):
        with self.lock(), self._instance_lock():
            if self.state is None:
                raise AutoDLError("本地尚无此 AutoDL 任务。")
            if self.state.get("phase") == "released":
                return self.state
            uuid = self.state.get("instance_uuid")
            if uuid is None and self.state["phase"] == "creating":
                uuid = self._reconcile_create()
            if uuid is None:
                raise AutoDLError("任务没有已确认的实例 UUID。")
            if self.state["phase"] == self.success_phase and self.api.status(uuid) in STOPPED:
                return self.state
            self._shutdown(uuid)
            self._save(self.success_phase if self.state.get(self.archive_key) else "stopped")
            return self.state

    def release(self):
        with self.lock(), self._instance_lock():
            if self.state is None or not self.state.get("instance_uuid"):
                raise AutoDLError("释放实例需要已登记的 AutoDL 实例。")
            if self.state["phase"] == "released":
                return self.state
            if self.state.get(self.archive_key):
                if self._verify_archive(self.archive_dir) != self.state[self.archive_key]:
                    raise AutoDLError("本地归档与先前确认的散列、日志或数量不同。")
            elif self.state.get("failed_archive"):
                if self._verify_failed_archive(self.directory / "failed-artifacts") != self.state["failed_archive"]:
                    raise AutoDLError("本地失败归档与先前确认的散列不同。")
            elif self.state.get("launch_requested") or self.state.get("shutdown_status") != "confirmed":
                raise AutoDLError("释放实例需要核验已启动运行的产物归档并确认关机。")
            uuid = self.state["instance_uuid"]
            if self.state.get("release_requested") and not any(row.get("uuid") == uuid for row in self.api.instances()):
                self._save("released", released_at=int(self.clock()))
                return self.state
            if self.api.status(uuid) not in STOPPED:
                raise AutoDLError("已确认关机的实例方可释放。")
            self._save("releasing", release_requested=True)
            try:
                self.api.release(uuid)
            except APIError as exc:
                if not exc.ambiguous:
                    raise
            for _ in range(5):
                if not any(row.get("uuid") == uuid for row in self.api.instances()):
                    self._save("released", released_at=int(self.clock()))
                    return self.state
                self.sleep(5)
            raise AutoDLError("释放请求已发出，实例仍出现在列表，请核对控制台后继续确认。")

    def recover_archive(self, source):
        with self.lock():
            if self.state is None or self.state["phase"] in {"prepared", "creating", "create_rejected", "released"}:
                raise AutoDLError("找不到可归档的已启动 AutoDL 任务。")
            successful = self.state.get("remote_exit_code") in {None, 0}
            final = self.archive_dir if successful else self.directory / "failed-artifacts"
            verify = self._verify_archive if successful else self._verify_failed_archive
            if final.exists():
                evidence = verify(final)
            else:
                with tempfile.TemporaryDirectory(dir=self.directory) as temp:
                    staging = Path(temp) / "archive"
                    staging.mkdir()
                    for item in ("runner.log", "exit_code"):
                        shutil.copyfile(source / item, staging / item)
                    if (source / "output").exists():
                        shutil.copytree(source / "output", staging / "output", symlinks=True)
                    evidence = verify(staging)
                    staging.replace(final)
            if successful:
                phase = self.success_phase if self.state.get("shutdown_status") == "confirmed" else "archived"
                self._save(phase, **{self.archive_key: evidence})
            else:
                self._save(failed_archive=evidence)
            return self.state

    def save_image(self, name):
        with self.lock(), self._instance_lock():
            if self.state is None or not self.state.get("instance_uuid") or self.state["phase"] == "released":
                raise AutoDLError("保存镜像需要尚未释放的已登记实例。")
            if self.state.get("image_save_pending"):
                if name != self.state["image_name"]:
                    raise AutoDLError("请沿用仍待核验的镜像名。")
                rows = [row for row in self.api.images() if row.get("name") == name]
                if len(rows) != 1 or not isinstance(rows[0].get("image_uuid"), str):
                    raise AutoDLError("镜像保存请求待核对，请先检查控制台。")
                self._save(saved_image_uuid=rows[0]["image_uuid"], image_save_pending=False)
                return self.state
            if self.state.get("saved_image_uuid") is not None:
                if name != self.state["image_name"]:
                    raise AutoDLError("此任务已经登记不同名称的镜像。")
                return self.state
            if any(row.get("name") == name for row in self.api.images()):
                raise AutoDLError("同名私有镜像已存在。")
            self._save(image_name=name, image_save_pending=True)
            result = self.api.save_image(self.state["instance_uuid"], name)
            uuid = result.get("image_uuid") if isinstance(result, dict) else None
            if not isinstance(uuid, str) or not uuid.startswith("image-"):
                raise AutoDLError("AutoDL 未返回有效镜像 UUID，请核对控制台。")
            self._save(saved_image_uuid=uuid, image_save_pending=False)
            return self.state


def register_cli(subparsers):
    labels = {
        "autodl-run": "检查配置或提交并跟踪 AutoDL 训练",
        "autodl-status": "查看本地 AutoDL 任务和可选实时实例状态",
        "autodl-stop": "请求 AutoDL 关机并确认状态",
        "autodl-release": "经产物核验后释放 AutoDL 实例",
        "autodl-save-image": "保存任务实例的 AutoDL 镜像",
        "autodl-recover-archive": "本地核验从 AutoDL 持久盘恢复的运行归档",
    }
    for command, label in labels.items():
        sub = subparsers.add_parser(command, help=label)
        sub.add_argument("config", type=Path)
        if command == "autodl-status":
            sub.add_argument("--live", action="store_true")
        elif command == "autodl-recover-archive":
            sub.add_argument("archive", type=Path)
        else:
            sub.add_argument("--execute", action="store_true", help="执行此配置指定的真实 AutoDL 资源操作")
        if command == "autodl-save-image":
            sub.add_argument("--name", required=True)
        sub.set_defaults(autodl_handler=run_cli)


def run_cli(args):
    controller = Controller(read_config(args.config))
    if args.command == "autodl-recover-archive":
        result = controller.recover_archive(args.archive)
    elif args.command == "autodl-run" and not args.execute:
        result = controller.check()
    elif args.command == "autodl-status" or not args.execute:
        result = controller.status(live=getattr(args, "live", False))
    elif args.command == "autodl-run":
        result = controller.run()
    elif args.command == "autodl-stop":
        result = controller.stop()
    elif args.command == "autodl-release":
        result = controller.release()
    else:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", args.name):
            raise AutoDLError("镜像名需要由字母、数字、点、下划线或连字符组成。")
        result = controller.save_image(args.name)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return int(args.command == "autodl-run" and args.execute and result["phase"] not in {
        "completed", "first_step_stopped", "released",
    })
