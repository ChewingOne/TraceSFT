"""Persist evidence investigations, budgeted reviews and run comparisons."""

import json
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from thesis_system.contracts import canonical_json, digest, require_disjoint
from thesis_system.diagnosis import REFERENCE_KIND, ReferenceIndex, apply_repair_plan, diagnose_one, make_repair_plan
from thesis_system.evaluation import JUDGE_STATES, PUBLIC, profile_for
from thesis_system.execution import summarize
from thesis_system.store import jsonl


DIAGNOSIS_SCHEMA_VERSION = "grounded-qa-diagnosis/2"
DIAGNOSIS_INPUT_VERSION = "grounded-qa-diagnosis-input/1"
_LEGACY_WORKFLOW_SHA256 = (
    "5989b0ee24bce799592ba8f3549a9aeda0b9452c729d12dc1f20f929a305b42f",
    "b001fb031c8c0c1f5c1cc2452a0b064ae75d95cb5079687ccc37b5514aa2af3f",
)


def _engine_hashes(profile):
    files = ("workflow.py", "diagnosis.py", "evaluation.py", profile.source_file)
    checksums = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    # The previous workflow versions used the same diagnosis rules and plan validation.
    legacy = tuple(digest({**checksums, "workflow.py": saved}) for saved in _LEGACY_WORKFLOW_SHA256)
    return (digest(checksums), *legacy)


def _diagnosis_inputs(run, items, samples):
    completed = []
    results = []
    excluded = []
    if {item["sample_id"] for item in items} != samples.keys():
        raise ValueError("运行样本与登记切分不一致。")
    for item in items:
        sample_id = item["sample_id"]
        sample = samples[sample_id]
        input_hash = item["input_hash"]
        if input_hash != digest(sample):
            raise ValueError(f"诊断输入指纹与登记数据不一致：{sample_id}")
        binding = {"sample_id": sample_id, "input_hash": input_hash}
        if item["status"] != "completed":
            excluded.append({**binding, "status": item["status"]})
            continue
        result = item["result"]
        if not isinstance(result, dict):
            raise ValueError(f"已完成样本缺少可用的归档回答或判定：{sample_id}")
        response, verdict = result.get("response"), result.get("verdict")
        if (not isinstance(response, str) or not response.strip() or not isinstance(verdict, dict)
                or verdict.get("status") not in JUDGE_STATES or not isinstance(verdict.get("reason"), str)):
            raise ValueError(f"已完成样本缺少可用的归档回答或判定：{sample_id}")
        completed.append({**binding, "response_sha256": sha256(response.encode("utf-8")).hexdigest(),
                          "verdict_sha256": digest(verdict)})
        results.append((sample, result))
    snapshot = {
        "schema_version": DIAGNOSIS_INPUT_VERSION,
        "run_status": run["status"], "dataset_id": run["dataset_id"], "split": run["config"]["split"],
        "completed_items": completed, "excluded_items": excluded,
    }
    return results, {**snapshot, "sha256": digest(snapshot)}


class Workflow:
    def __init__(self, store):
        self.store = store
        with closing(store._connect()) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS diagnoses (
                    diagnosis_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    reference_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS repairs (
                    repair_id TEXT PRIMARY KEY,
                    diagnosis_id TEXT NOT NULL REFERENCES diagnoses(diagnosis_id),
                    child_dataset_id TEXT REFERENCES datasets(dataset_id),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def list_diagnoses(self):
        with closing(self.store._connect()) as db:
            rows = db.execute("SELECT diagnosis_id, run_id, reference_id FROM diagnoses ORDER BY created_at DESC, diagnosis_id").fetchall()
        return [dict(row) for row in rows]

    def get_diagnosis(self, diagnosis_id):
        with closing(self.store._connect()) as db:
            row = db.execute("SELECT payload FROM diagnoses WHERE diagnosis_id = ?", (diagnosis_id,)).fetchone()
        if row is None:
            raise ValueError("未找到该诊断记录。")
        return json.loads(row["payload"])

    @staticmethod
    def can_diagnose(run):
        return (run["status"] in {"completed", "failed"} and run["completed"] > 0
                and run["config"]["split"] != "model_test")

    def create_diagnosis(self, run_id, reference_id, top_k=8):
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("每题检索数须为 1 至 100。")
        run, items = self.store.read_run_with_items(run_id)
        if run["config"]["split"] == "model_test":
            raise ValueError("最终测试切分保留用于报告，诊断请选择开发或反馈切分。")
        if not self.can_diagnose(run):
            raise ValueError("诊断需要一次已结束且至少有一条样本完成的评测运行。")
        if self.store.get_dataset(reference_id)["role"] != "reference_qa":
            raise ValueError("请选择已登记的 reference_qa 参考问答库。")
        reference = self.store.read_records(reference_id)
        source_samples = self.store.read_records(run["dataset_id"])
        require_disjoint(reference, source_samples)
        samples = {record["sample_id"]: record for record in source_samples if record["split"] == run["config"]["split"]}
        profile = profile_for(list(samples.values()))
        if profile != profile_for(reference) or run["config"]["profile"] != profile.identifier:
            raise ValueError("评测运行和参考库需要使用同一个领域配置。")
        results, input_snapshot = _diagnosis_inputs(run, items, samples)
        engine_hash = _engine_hashes(profile)[0]
        diagnosis_id = "diag_" + digest([DIAGNOSIS_SCHEMA_VERSION, run["fingerprint"], input_snapshot["sha256"],
                                         reference_id, top_k, engine_hash])
        index = ReferenceIndex(reference)
        findings = [
            diagnose_one(sample, result, index, profile, limit=top_k)
            for sample, result in results if result["verdict"]["status"] != "pass"
        ]
        counts = Counter(candidate["status"] for finding in findings for candidate in finding["candidates"])
        supported = sum(finding["status"] == "supported" for finding in findings)
        excluded_errors = sum(item["status"] == "failed" for item in input_snapshot["excluded_items"])
        payload = {
            "diagnosis_schema_version": DIAGNOSIS_SCHEMA_VERSION,
            "diagnosis_id": diagnosis_id, "run_id": run_id, "reference_id": reference_id,
            "reference_kind": REFERENCE_KIND, "profile": profile.identifier, "top_k": top_k,
            "engine_hash": engine_hash, "input_snapshot": input_snapshot, "findings": findings,
            "metrics": {
                "total_items": len(items), "completed_items": len(results), "passed_items": len(results) - len(findings),
                "excluded_technical_errors": excluded_errors,
                "excluded_unfinished_items": len(input_snapshot["excluded_items"]) - excluded_errors,
                "diagnosed_items": len(findings), "supported": supported,
                "insufficient_evidence": len(findings) - supported, "candidate_statuses": dict(counts),
            },
        }
        if profile == PUBLIC:
            payload["scope_note"] = "公开 TAT-QA 的当前规则仅支持参考记录检索，缺少独立核验数值缺陷并确认同类修复的规则。"
        with closing(self.store._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO diagnoses (diagnosis_id, run_id, reference_id, payload) VALUES (?, ?, ?, ?)",
                (diagnosis_id, run_id, reference_id, canonical_json(payload)),
            )
        return self.get_diagnosis(diagnosis_id)

    def list_repairs(self):
        with closing(self.store._connect()) as db:
            rows = db.execute("SELECT repair_id, diagnosis_id, child_dataset_id FROM repairs ORDER BY created_at DESC, repair_id").fetchall()
        return [dict(row) for row in rows]

    def get_repair(self, repair_id):
        with closing(self.store._connect()) as db:
            row = db.execute("SELECT payload, child_dataset_id FROM repairs WHERE repair_id = ?", (repair_id,)).fetchone()
        if row is None:
            raise ValueError("未找到该修复记录。")
        child_id = row["child_dataset_id"]
        return {**json.loads(row["payload"]), "status": "committed" if child_id else "planned", "child_dataset_id": child_id}

    def create_repair(self, diagnosis_id, strategy, budget):
        if type(budget) is not int or not 1 <= budget <= 5000:
            raise ValueError("请求的条数需为 1 至 5000。")
        diagnosis = self.get_diagnosis(diagnosis_id)
        parent_id = diagnosis["reference_id"]
        records = self.store.read_records(parent_id)
        profile = profile_for(records)
        engine_hash = diagnosis["engine_hash"]
        if engine_hash not in _engine_hashes(profile):
            raise ValueError("诊断规则已更新，请根据对应运行与参考库重新生成诊断。")
        effective = min(budget, len({
            candidate["sample_id"] for finding in diagnosis["findings"] for candidate in finding["candidates"]
            if candidate["status"] == "matching_defect"
        }))
        selected = make_repair_plan(
            diagnosis["findings"], records, profile, budget=effective, parent_dataset_id=parent_id, strategy=strategy,
        )
        repair_id = "repair_" + digest([diagnosis_id, strategy, budget, effective, engine_hash])
        payload = {
            **selected, "repair_id": repair_id, "diagnosis_id": diagnosis_id, "engine_hash": engine_hash,
            "metrics": {
                "requested_budget": budget, "effective_budget": effective, "used_budget": selected["used_budget"],
                "candidate_count": selected["candidate_count"], "approved": len(selected["patches"]),
                "skipped": len(selected["skipped"]),
            },
        }
        with closing(self.store._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO repairs (repair_id, diagnosis_id, payload) VALUES (?, ?, ?)",
                (repair_id, diagnosis_id, canonical_json(payload)),
            )
        return self.get_repair(repair_id)

    def commit_repair(self, repair_id):
        plan = self.get_repair(repair_id)
        if plan["status"] == "committed":
            return plan
        parent_id = plan["parent_dataset_id"]
        records = self.store.read_records(parent_id)
        profile = profile_for(records)
        if plan["engine_hash"] not in _engine_hashes(profile):
            raise ValueError("修复规则已更新，请重新生成修复计划。")
        revised = apply_repair_plan(plan, records, profile, parent_dataset_id=parent_id)
        snapshot = self.store._stage_snapshot(jsonl(revised), "reference_qa", parent_id=parent_id)
        child_id = snapshot["dataset_id"]
        with closing(self.store._connect()) as db, db:
            self.store._register_snapshot(db, snapshot, parent_id=parent_id)
            updated = db.execute(
                "UPDATE repairs SET child_dataset_id = ? WHERE repair_id = ? "
                "AND (child_dataset_id IS NULL OR child_dataset_id = ?)",
                (child_id, repair_id, child_id),
            )
            if updated.rowcount != 1:
                raise ValueError("修复计划已发生变化，请重新读取后提交。")
        return self.get_repair(repair_id)

    def compare(self, run_ids):
        if len(set(run_ids)) < 2 or len(set(run_ids)) != len(run_ids):
            raise ValueError("请选择至少两次不同的评测运行。")
        reports = [summarize(self.store, run_id) for run_id in run_ids]
        if any(report["run"]["status"] not in {"completed", "failed"} for report in reports):
            raise ValueError("请选择已结束的运行。")
        inputs = [[(item["sample_id"], item["input_hash"]) for item in report["items"]] for report in reports]
        outputs = [
            [item["result"]["response"] if item["result"] else None for item in report["items"]]
            for report in reports
        ]
        matched_inputs = all(items == inputs[0] for items in inputs[1:])
        matched_responses = matched_inputs and None not in outputs[0] and all(items == outputs[0] for items in outputs[1:])
        if matched_responses:
            note = "各运行的样本、输入指纹和回答一致，可比较评测方式。"
        elif matched_inputs:
            note = "各运行使用同一批输入，回答有差异或缺失。统计同时反映生成与评测条件。"
        else:
            note = "运行使用的样本或输入内容不同，以下统计按各自运行解释。"
        return {
            "runs": [{"run": report["run"], "metrics": report["metrics"]} for report in reports],
            "matched_inputs": matched_inputs, "matched_responses": matched_responses, "note": note,
        }
