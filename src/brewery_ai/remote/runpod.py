"""RunPod REST API provider for the rental target (roadmap P5.3).

Talks to RunPod's REST API v1 (``https://rest.runpod.io/v1``) with a ``RUNPOD_API_KEY``:

    POST   /pods           create a pod (GPU type, image, disk, SSH port, env with the public key)
    GET    /pods/{pod_id}  poll until it has a public IP + SSH port mapping
    DELETE /pods/{pod_id}  terminate (stops the meter)

RunPod injects ``PUBLIC_KEY`` into its official images so the pod accepts Brewery's SSH key
(``~/.ssh/brewery_ed25519`` by default, created on first use). ``provision`` refuses a pod whose
``costPerHr`` is above ``max_hourly`` (deleting it again); the hard budget cap lives in
:class:`brewery_ai.remote.rental.RentalTarget`. The HTTP transport is injectable, so the request
shapes are unit-tested without an account; a real run needs a RunPod API key with a little credit.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brewery_ai.remote.rental import RentalInstance
from brewery_ai.remote.sshutil import DEFAULT_KEY, SSHSpec, ensure_key

RUNPOD_API = "https://rest.runpod.io/v1"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

# Brewery catalog key -> RunPod gpuTypeId
GPU_TYPE_IDS = {
    "t4": "NVIDIA T4",
    "v100": "NVIDIA V100",
    "rtx3090": "NVIDIA GeForce RTX 3090",
    "rtx4090": "NVIDIA GeForce RTX 4090",
    "rtx5090": "NVIDIA GeForce RTX 5090",
    "a6000": "NVIDIA RTX A6000",
    "rtx6000ada": "NVIDIA RTX 6000 Ada Generation",
    "l4": "NVIDIA L4",
    "l40s": "NVIDIA L40S",
    "a100_40": "NVIDIA A100 40GB PCIe",
    "a100_80": "NVIDIA A100 80GB PCIe",
    "h100_pcie": "NVIDIA H100 PCIe",
    "h100": "NVIDIA H100 80GB HBM3",
    "h100_nvl": "NVIDIA H100 NVL",
    "h200": "NVIDIA H200",
    "b200": "NVIDIA B200",
}

Http = Callable[[str, str, dict[str, Any] | None], Any]


class RunPodError(RuntimeError):
    """A RunPod API call failed (bad key, no capacity, quota, ...)."""


def gpu_type_id(gpu: str) -> str:
    """RunPod gpuTypeId for a Brewery catalog key, a catalog GPU name or a raw RunPod id."""
    from brewery_ai.hardware.gpus import BY_KEY

    key = str(gpu).strip()
    if key in GPU_TYPE_IDS:
        return GPU_TYPE_IDS[key]
    card = BY_KEY.get(key.lower())
    if card is not None:
        return GPU_TYPE_IDS.get(card.key, card.name)
    if " " in key:
        return key  # a RunPod gpuTypeId such as "NVIDIA GeForce RTX 4090"
    raise RunPodError(f"unknown GPU {gpu!r}: pass a catalog key (e.g. rtx4090, a100_80, h100) or a RunPod gpuTypeId")


def _default_http(api_key: str, base_url: str = RUNPOD_API, timeout: float = 60.0) -> Http:
    def request(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        url = base_url.rstrip("/") + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "brewery-ai",
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8") or "{}"
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RunPodError(f"RunPod {method} {path} failed: HTTP {exc.code} {detail}") from exc
        except OSError as exc:
            raise RunPodError(f"RunPod {method} {path} failed: {exc}") from exc
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise RunPodError(f"RunPod {method} {path} returned no JSON: {raw[:200]}") from exc

    return request


class RunPodProvider:
    """RentalProvider backed by RunPod's REST API (P5.3)."""

    name = "runpod"

    def __init__(self, api_key: str | None = None, *, http: Http | None = None, base_url: str = RUNPOD_API,
                 image: str = DEFAULT_IMAGE, ssh_key: Path | str = DEFAULT_KEY, public_key: str | None = None,
                 container_disk_gb: int = 60, cloud_type: str = "COMMUNITY", gpu_count: int = 1,
                 poll_interval: float = 5.0, wait_timeout: float = 900.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.api_key = api_key if api_key is not None else os.environ.get("RUNPOD_API_KEY", "")
        if http is None and not self.api_key:
            raise RunPodError("no RunPod API key: set RUNPOD_API_KEY (https://www.runpod.io/console/user/settings)")
        self.http: Http = http if http is not None else _default_http(self.api_key, base_url)
        self.image = image
        self.ssh_key = Path(ssh_key)
        self.public_key = public_key
        self.container_disk_gb = int(container_disk_gb)
        self.cloud_type = cloud_type
        self.gpu_count = int(gpu_count)
        self.poll_interval = float(poll_interval)
        self.wait_timeout = float(wait_timeout)
        self._sleep = sleep
        self._clock = clock

    # -- RentalProvider ------------------------------------------------------

    def provision(self, *, gpu: str, spot: bool = False, max_hourly: float = 1.0, name: str | None = None) -> RentalInstance:
        gpu_type = gpu_type_id(gpu)
        public_key = self.public_key
        if public_key is None:
            self.ssh_key, public_key, _ = ensure_key(self.ssh_key)
        body = {
            "name": name or f"brewery-{gpu_type.split()[-1].lower()}-{int(self._clock())}",
            "imageName": self.image,
            "gpuTypeIds": [gpu_type],
            "gpuCount": self.gpu_count,
            "containerDiskInGb": self.container_disk_gb,
            "volumeInGb": 0,
            "ports": ["22/tcp"],
            "env": {"PUBLIC_KEY": public_key},
            "cloudType": self.cloud_type,
            "interruptible": bool(spot),
        }
        created = self.http("POST", "/pods", body) or {}
        pod_id = str(created.get("id") or "")
        if not pod_id:
            raise RunPodError(f"RunPod did not return a pod id: {created}")
        try:
            pod = self._wait_ready(pod_id)
        except RunPodError:
            self.terminate_id(pod_id)
            raise
        cost = float(pod.get("costPerHr") or created.get("costPerHr") or 0.0)
        if cost <= 0:
            self.terminate_id(pod_id)
            raise RunPodError(f"RunPod pod {pod_id} came back without a price; terminated it")
        if cost > float(max_hourly) + 1e-9:
            self.terminate_id(pod_id)
            raise RunPodError(f"RunPod priced {gpu_type} at ${cost:.2f}/h, above the ${float(max_hourly):.2f}/h limit; terminated the pod")
        ip = str(pod.get("publicIp") or "")
        port = int((pod.get("portMappings") or {}).get("22") or 0)
        if not ip or not port:
            self.terminate_id(pod_id)
            raise RunPodError(f"RunPod pod {pod_id} is running but has no public SSH address: {pod}")
        spec = SSHSpec(host=ip, user="root", port=port, key=str(self.ssh_key), provider=self.name)
        return RentalInstance(provider=self.name, instance_id=pod_id, spec=spec, hourly_cost=cost, spot=bool(spot))

    def terminate(self, instance: RentalInstance) -> None:
        self.terminate_id(instance.instance_id)

    # -- helpers -------------------------------------------------------------

    def terminate_id(self, pod_id: str) -> None:
        self.http("DELETE", f"/pods/{pod_id}", None)

    def _wait_ready(self, pod_id: str) -> dict[str, Any]:
        deadline = self._clock() + self.wait_timeout
        while True:
            pod = self.http("GET", f"/pods/{pod_id}", None) or {}
            last = pod if isinstance(pod, dict) else {}
            status = str(last.get("desiredStatus") or last.get("status") or "").upper()
            if status in ("EXITED", "TERMINATED", "DEAD"):
                raise RunPodError(f"RunPod pod {pod_id} ended while starting ({status})")
            if last.get("publicIp") and (last.get("portMappings") or {}).get("22"):
                return last
            if self._clock() >= deadline:
                raise RunPodError(f"RunPod pod {pod_id} was not ready after {self.wait_timeout:.0f}s (last status {status or 'unknown'})")
            self._sleep(self.poll_interval)
