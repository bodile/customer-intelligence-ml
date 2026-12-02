"""Resolved configuration and calendar conventions."""

from datetime import date, timedelta
from pathlib import Path

import yaml

TASKS = ("lead", "churn", "value")
FOLDS = ("train", "calibration", "validation", "test")


def load_config(path: Path, profile: str) -> dict:
    settings = yaml.safe_load(path.read_text())
    settings["generation"] = settings.pop("profiles")[profile]
    settings["profile"] = profile
    if settings["months"] != 78 or settings["delay_buffer_days"] != 30:
        raise ValueError("This release requires 78 months and a 30-day observation buffer")
    if not 8 <= settings["lead_day"] <= 20:
        raise ValueError("Lead cohort day must follow the acquisition reporting window")
    for task in TASKS:
        previous_end = 0
        for fold in FOLDS:
            start, end = settings["folds"][task][fold]
            if not previous_end < start <= end <= settings["months"]:
                raise ValueError(f"{task} fold {fold} is out of order or out of range")
            previous_end = end
    return settings


def month_start(config: dict, month: int) -> date:
    first = date.fromisoformat(config["start_month"])
    if first.day != 1:
        raise ValueError("start_month must be the first day of a month")
    year, offset = divmod(first.month + month - 2, 12)
    return date(first.year + year, offset + 1, 1)


def month_end(config: dict, month: int) -> date:
    return month_start(config, month + 1) - timedelta(days=1)


def decision_day(config: dict, task: str, month: int) -> date:
    if task == "lead":
        return month_start(config, month).replace(day=config["lead_day"])
    return month_end(config, month)
