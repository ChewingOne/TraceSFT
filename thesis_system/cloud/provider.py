"""Transports for the AutoDL Container Pro API and an SSH-key-enabled image."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = "https://api.autodl.com/api/v1/dev/instance/pro/"
STOPPED = {"stopped", "shutdown", "powered_off"}


class AutoDLError(ValueError):
    pass


class APIError(AutoDLError):
    def __init__(self, operation, code, *, ambiguous=False):
        self.code = code
        self.ambiguous = ambiguous
        super().__init__(f"AutoDL {operation} 失败（{code}）。")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class AutoDLPro:
    def __init__(self, token=None, opener=None):
        self.token = token if token is not None else os.environ.get("AUTODL_TOKEN", "")
        if not self.token.strip() or any(char in self.token for char in "\r\n"):
            raise AutoDLError("请通过 AUTODL_TOKEN 提供 AutoDL 开发者令牌。")
        self.opener = opener if opener is not None else build_opener(_NoRedirect())

    def _request(self, method, operation, args, *, legacy_body=False):
        url = ROOT + operation
        data = json.dumps(args).encode()
        if method == "GET" and not legacy_body:
            url += "?" + urlencode(args)
            data = None
        request = Request(url, method=method, data=data, headers={
            "Authorization": self.token, "Content-Type": "application/json", "Accept": "application/json",
        })
        try:
            with self.opener.open(request, timeout=60 if operation == "create" else 15) as response:
                payload = response.read(2_000_000)
            body = json.loads(payload)
        except HTTPError as exc:
            with exc:
                try:
                    data = json.loads(exc.read(8192))
                    code = data.get("code") if isinstance(data, dict) else None
                except (OSError, ValueError):
                    code = None
            label = f"HTTP {exc.code}"
            if isinstance(code, str) and code != self.token and re.fullmatch(r"[A-Za-z0-9_.-]{1,50}", code):
                label += f" {code}"
            raise APIError(operation, label, ambiguous=exc.code not in {400, 401, 403, 404, 422}) from None
        except (URLError, OSError, ValueError):
            raise APIError(operation, "网络或响应异常", ambiguous=True) from None
        if not isinstance(body, dict) or "code" not in body:
            raise APIError(operation, "响应缺少状态码", ambiguous=True)
        if body["code"] != "Success":
            code = body["code"]
            if method == "GET" and not legacy_body and code == "RequestParameterIsWrong":
                return self._request(method, operation, args, legacy_body=True)
            message = body.get("msg")
            if (operation == "create" and code == "InternalError" and isinstance(message, str)
                    and message.strip() in {"当前算力规格暂无库存, 请修改配置或稍等再试",
                                            "当前算力规格暂无库存，请修改配置或稍等再试"}):
                raise APIError(operation, "GPUOutOfStock")
            if isinstance(code, str) and code != self.token and re.fullmatch(r"[A-Za-z0-9_.-]{1,50}", code):
                raise APIError(operation, code, ambiguous=code in {"InternalError", "ServiceUnavailable", "Timeout"})
            raise APIError(operation, "API 拒绝请求", ambiguous=True)
        if "data" not in body:
            raise APIError(operation, "响应缺少数据", ambiguous=True)
        return body["data"]

    def create(self, **args):
        return self._request("POST", "create", args)

    def status(self, uuid):
        status = self._request("GET", "status", {"instance_uuid": uuid})
        if not isinstance(status, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", status):
            raise APIError("status", "状态格式异常", ambiguous=True)
        return status

    def snapshot(self, uuid):
        snapshot = self._request("GET", "snapshot", {"instance_uuid": uuid})
        if not isinstance(snapshot, dict):
            raise APIError("snapshot", "详情格式异常", ambiguous=True)
        return snapshot

    def instances(self):
        return self._list("list")

    def _list(self, operation):
        page = 1
        while True:
            listing = self._request("POST", operation, {"page_index": page, "page_size": 50})
            rows = listing.get("list") if isinstance(listing, dict) else None
            max_page = listing.get("max_page") if isinstance(listing, dict) else None
            if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
                    or type(max_page) is not int or not 0 <= max_page <= 1000):
                raise APIError(operation, "列表格式异常", ambiguous=True)
            yield from rows
            if page >= max_page:
                return
            page += 1

    def power_on(self, uuid, start_command):
        self._request("POST", "power_on", {"instance_uuid": uuid, "payload": "gpu", "start_command": start_command})

    def power_off(self, uuid):
        self._request("POST", "power_off", {"instance_uuid": uuid})

    def release(self, uuid):
        self._request("POST", "release", {"instance_uuid": uuid})

    def save_image(self, uuid, name):
        return self._request("POST", "image/save", {"instance_uuid": uuid, "image_name": name})

    def images(self):
        return self._list("image/private/list")


class SSH:
    def __init__(self, snapshot, *, identity_file=None):
        self.host = snapshot.get("proxy_host")
        self.port = snapshot.get("ssh_port")
        if (not isinstance(self.host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{1,252}", self.host)
                or type(self.port) is not int or not 1 <= self.port <= 65535):
            raise AutoDLError("AutoDL 实例详情缺少有效的 SSH 接入地址。")
        self.options = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2"]
        if identity_file is not None:
            self.options.extend(["-o", "IdentitiesOnly=yes", "-i", str(identity_file)])
        self.target = "root@" + self.host

    def _invoke(self, command, operation, timeout, *, stdout=subprocess.PIPE):
        environment = os.environ.copy()
        environment.pop("AUTODL_TOKEN", None)
        try:
            return subprocess.run(command, stdout=stdout, stderr=subprocess.DEVNULL, timeout=timeout, check=True,
                                  env=environment).stdout
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            raise AutoDLError(f"AutoDL SSH {operation}失败，请检查已登记的公钥、主机指纹与网络。") from None

    def command(self, script, operation, timeout=25):
        command = ["ssh", *self.options, "-p", str(self.port), self.target, shlex.join(["/bin/sh", "-c", script])]
        return self._invoke(command, operation, timeout).decode("utf-8", errors="replace").strip()

    def upload(self, path, remote, timeout):
        self._invoke(["scp", *self.options, "-P", str(self.port), str(Path(path).resolve()), f"{self.target}:{remote}"],
                     "上传训练包", timeout)

    def download_archive(self, directory, path, timeout, *, successful):
        base = shlex.join(["tar", "-C", directory, "-cf", "-", "runner.log", "exit_code"])
        script = base + " output" if successful else shlex.join([
            "/bin/sh", "-c", f"if [ -d {shlex.quote(directory + '/output')} ]; then {base} output; else {base}; fi",
        ])
        command = ["ssh", *self.options, "-p", str(self.port), self.target, script]
        with Path(path).open("wb") as output:
            self._invoke(command, "下载运行归档", timeout, stdout=output)
