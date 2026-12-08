"""Build an isolated workbench using E7's actual archived API responses, entirely offline."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from thesis_system.contracts import canonical_json, digest
from thesis_system.evaluation import judge_messages, profile_for
from thesis_system.execution import _evaluation_result
from thesis_system.store import Store, atomic_write
from thesis_system.studies.deepseek_judge_study import indexed, load_checkpoint, observed, read_json


def verified_items(store, archive, protocol, summary):
    protocol_hash = digest(protocol)
    if summary["protocol_hash"] != protocol_hash or summary["source"] != protocol["source_study"]:
        raise ValueError("E7 汇总与该批冻结协议不一致。")
    source = store.get_run(protocol["source_run_id"])
    local_run, local_items = store.read_run_with_items(protocol["local_judge_run_id"])
    local = indexed(local_items)
    if local_run["dataset_id"] != source["dataset_id"] or local_run["config"] != protocol["local_config"]:
        raise ValueError("归档本地裁判或数据集身份不一致。")
    records = [x for x in store.read_records(source["dataset_id"]) if x["split"] == source["config"]["split"]]
    samples, profile = indexed(records), profile_for(records)
    paired = indexed(read_json(archive / "paired.json"))
    bindings = indexed(protocol["cases"])
    if not (bindings.keys() == samples.keys() == paired.keys() == local.keys()) or len(samples) != summary["sample_count"]:
        raise ValueError("E7、来源工作区与配对文件的样本集合不一致。")
    items, response_ids, states = [], set(), Counter()
    for key, sample in samples.items():
        prediction = store.read_prediction(source["run_id"], key)
        if prediction is None:
            raise ValueError(f"来源工作区缺少原答：{key}")
        response = prediction["response"]
        result = _evaluation_result(profile, sample, prediction)
        rule = result["verdict"]
        required = rule["status"] == "unresolved" and prediction.get("finish_reason") != "length"
        binding = {
            "sample_id": key, "input_hash": digest(sample), "response_hash": sha256(response.encode()).hexdigest(),
            "judge_required": required, "messages_hash": digest(judge_messages(sample, response)) if required else None,
        }
        row = paired[key]
        local_result = local[key]["result"]
        local_state = "technical_error" if local[key]["status"] == "failed" else local_result["verdict"]["status"]
        if (bindings[key] != binding or any(row[k] != v for k, v in binding.items())
                or row["question"] != sample["question"] or row["response"] != response
                or local[key]["input_hash"] != binding["input_hash"] or local_result["response"] != response
                or row["local"] != local_state):
            raise ValueError(f"输入、原答、原裁判或提示绑定不符：{key}")
        case = {"binding": binding, "sample": sample, "rule": rule}
        obs = load_checkpoint(archive, case, protocol_hash)
        if obs is None or obs != row["remote_observation"] or obs["state"] != row["deepseek"]:
            raise ValueError(f"逐题回包、判定或其散列不符：{key}")
        if required:
            api = obs["api"]
            if (api["response_id"] in response_ids or not api["response_id"]
                    or api["requested_model"] != protocol["remote"]["model"]
                    or observed(case, {**api, "response": obs["raw"]}) != obs):
                raise ValueError(f"归档回包重复或重新解析不符：{key}")
            response_ids.add(api["response_id"])
            result.update(judge_raw=obs["raw"], judge_metrics=api)
        elif obs != {"state": rule["status"], "verdict": rule}:
            raise ValueError(f"继承的规则判定不符：{key}")
        if "verdict" in obs:
            result["verdict"] = obs["verdict"]
        states[obs["state"]] += 1
        items.append((key, binding["input_hash"], "failed" if obs["state"] == "technical_error" else "completed",
                      canonical_json(result), obs.get("error"), canonical_json(prediction)))
    expected = {k: v for k, v in summary["metrics"]["deepseek"]["states"].items() if v}
    if dict(states) != expected or len(response_ids) != summary["cost"]["returned_judge_responses"]:
        raise ValueError("重建的逐题状态或实际响应数与 E7 汇总不符。")
    return source, items


def publish(store, archive, protocol, summary):
    source, items = verified_items(store, archive, protocol, summary)
    provenance = {
        "study": "E7", "source_study": protocol["source_study"], "protocol_hash": digest(protocol),
        "local_judge_run_id": protocol["local_judge_run_id"],
        "archived_judge_responses": summary["cost"]["returned_judge_responses"],
        "new_generation_calls": 0, "new_judge_calls": 0,
    }
    config = {
        **protocol["local_config"], "prediction_run_id": source["run_id"],
        "prediction_prompt_version": source["config"]["prompt_version"], "scope": "imported_e7_deepseek_observations",
        "judge_backend": "deepseek", "judge_model": protocol["remote"]["model"],
        "judge_endpoint": protocol["remote"]["endpoint"], "judge_protocol": protocol["remote"]["protocol"],
        "judge_temperature": protocol["remote"]["temperature"], "judge_thinking": False,
        "judge_archive": provenance, "implementation_hash": digest(protocol["implementation"]),
    }
    fingerprint = digest([source["dataset_id"], config])
    run_id = "e7_" + fingerprint
    status = "failed" if any(item[2] == "failed" for item in items) else "completed"
    with closing(store._connect()) as db, db:
        previous = db.execute("SELECT config FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if previous is None:
            db.execute("INSERT INTO runs(run_id,fingerprint,dataset_id,config,status,finished_at) "
                       "VALUES (?,?,?,?,?,CURRENT_TIMESTAMP)",
                       (run_id, fingerprint, source["dataset_id"], canonical_json(config), status))
            db.executemany("INSERT INTO run_items(run_id,sample_id,input_hash,status,result,error) VALUES (?,?,?,?,?,?)",
                           ((run_id, *item[:5]) for item in items))
            db.executemany("INSERT INTO run_predictions(run_id,sample_id,prediction) VALUES (?,?,?)",
                           ((run_id, item[0], item[5]) for item in items))
        elif json.loads(previous["config"]) != config:
            raise ValueError("已有导入任务的配置与归档不符。")
        stored = db.execute(
            "SELECT sample_id,input_hash,status,result,error,prediction FROM run_items "
            "JOIN run_predictions USING(run_id,sample_id) WHERE run_id=? ORDER BY sample_id", (run_id,),
        )
        if [tuple(row) for row in stored] != sorted(items):
            raise ValueError("工作台已存结果与经核验的 E7 归档不一致。")
    return {"run_id": run_id, "paired_samples": len(items), **provenance}


def import_batch(cohort, output):
    base = Path(".thesis")
    source = base / ("formal/evaluation/state" if cohort == "e1" else "holdout-40-run/state")
    archive = base / ("deepseek-judge-" + cohort)
    protocol, summary = [read_json(archive / filename) for filename in ("protocol.json", "summary.json")]
    if protocol["study"] != "E7" or protocol["source_study"] != cohort.upper():
        raise ValueError("请选择相应的 E7 批次。")
    target = (output / cohort).resolve()
    if any(target.is_relative_to(p.resolve()) or p.resolve().is_relative_to(target) for p in (source, archive)):
        raise ValueError("请选择独立于原实验的工作台目录。")
    output.mkdir(parents=True, exist_ok=True)
    if target.exists():
        receipt = read_json(target / "import.json")
        if receipt.get("protocol_hash") != digest(protocol):
            raise ValueError("该目录已包含另一批实验。")
        result = publish(Store(target), archive, protocol, summary)
        if result != receipt:
            raise ValueError("现有导入记录与归档不符。")
        return result
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "state"
        copytree(source, stage)
        result = publish(Store(stage), archive, protocol, summary)
        atomic_write(stage / "import.json", json.dumps(result, ensure_ascii=False, indent=2).encode())
        stage.rename(target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("e1", "e6", "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path(".thesis/deepseek-workbench"))
    args = parser.parse_args()
    for batch in (("e1", "e6") if args.cohort == "both" else (args.cohort,)):
        print(json.dumps(import_batch(batch, args.out), ensure_ascii=False, indent=2))
