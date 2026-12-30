"""Cost tracking: GPU hours turned into money with the catalog rental prices. 
 
price_for(gpu_key) is the typical hourly price of a card (None when the catalog has no 
price for it); cost_usd(gpu_key, hours) multiplies it; job_cost_usd(gpu_key, seconds) 
does the same for a job wall-clock runtime. The runner records the estimate as cost_usd 
in the final metrics, and brewery estimate prints it before a job starts. 
""" 
 
from __future__ import annotations

import logging
from typing import Any

from brewery_ai.hardware.gpus import BY_KEY

log = logging.getLogger("brewery.cost") 
 
 
def price_for(gpu_key: str | None, provider: str | None = None) -> float | None: 
    """Typical hourly rental price of a catalog GPU (None when unknown).""" 
    if not gpu_key: 
        return None 
    gpu = BY_KEY.get(str(gpu_key)) 
    if gpu is None: 
        return None 
    try: 
        return gpu.price(provider) 
    except Exception: 
        return None 
 
 
def cost_usd(gpu_key: str | None, hours: float | None, provider: str | None = None, *, num_gpus: int = 1) -> float | None: 
    """Dollar cost of running num_gpus cards for hours (None when the price is unknown).""" 
    if hours is None or hours <= 0: 
        return None 
    price = price_for(gpu_key, provider) 
    if price is None: 
        return None 
    return round(price * float(hours) * max(1, int(num_gpus)), 2) 
 
 
def job_cost_usd(gpu_key: str | None, seconds: float | None, num_gpus: int = 1, provider: str | None = None) -> float | None: 
    """Dollar cost of a run that took seconds wall-clock on num_gpus cards.""" 
    if not seconds or seconds <= 0: 
        return None 
    return cost_usd(gpu_key, float(seconds) / 3600.0, provider, num_gpus=num_gpus) 
 
 
def estimate_job_cost(job: Any, hours: float | None, gpu_key: str | None = None, provider: str | None = None) -> float | None: 
    """Estimated cost of a job from its runtime.num_gpus and the price of the GPU.""" 
    num_gpus = getattr(getattr(job, "runtime", None), "num_gpus", 1) or 1  
    return job_cost_usd(gpu_key, None if hours is None else hours * 3600.0, num_gpus=num_gpus, provider=provider) 
