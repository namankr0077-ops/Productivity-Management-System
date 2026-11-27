#!/usr/bin/env python3
"""
TaskFlow Pro: Unified Task Management & Productivity Analytics System
=====================================================================
A complete single-file Python application integrating:
  - Phase 1: Structured task schema, priority rules, and overdue state detection
  - Phase 2: Full CRUD operations, search/filtering, and atomic JSON/CSV persistence
  - Phase 3: Pandas statistical aggregation & 4-panel Matplotlib dashboard export
  - Phase 4: Custom exception hierarchy, strict validation, and 12-case test suite
  - Phase 5: Interactive CLI and automated --demo / --test execution modes
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")  # Headless-safe backend for reliable PNG generation
    import matplotlib.pyplot as plt
except ImportError as exc:
    sys.exit(
        f"[ERROR] Missing required dependency: {exc.name}.\n"
        "Please install required packages using: pip install pandas matplotlib"
    )


# ==============================================================================
# DOMAIN CONSTANTS & CUSTOM EXCEPTIONS (Phase 1 & Phase 4)
# ==============================================================================

VALID_CATEGORIES: Tuple[str, ...] = ("Work", "Study", "Personal", "Health", "Finance")
VALID_PRIORITIES: Tuple[str, ...] = ("Critical", "High", "Medium", "Low")
VALID_STATUSES: Tuple[str, ...] = ("Pending", "In Progress", "Completed", "Overdue")
PRIORITY_WEIGHTS: Dict[str, int] = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}

DEFAULT_DATA_FILE = "tasks_data.json"
DEFAULT_CSV_FILE = "productivity_summary.csv"
DEFAULT_CHART_FILE = "productivity_dashboard.png"


class TaskTrackerError(Exception):
    """Base exception for all TaskFlow Pro errors."""


class TaskValidationError(TaskTrackerError):
    """Raised when task attributes violate business or boundary rules."""


class TaskNotFoundError(TaskTrackerError):
    """Raised when a requested task ID does not exist in storage."""


class StorageCorruptedError(TaskTrackerError):
    """Raised when the JSON storage file cannot be parsed cleanly."""


# ==============================================================================
# DATA MODEL & VALIDATION (Phase 1 & Phase 2)
# ==============================================================================


def parse_iso_date(date_str: str, field_name: str) -> date:
    """Validate and parse an ISO YYYY-MM-DD date string."""
    if not isinstance(date_str, str) or not date_str.strip():
        raise TaskValidationError(f"{field_name} must be a non-empty YYYY-MM-DD string.")
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except ValueError as err:
        raise TaskValidationError(
            f"Invalid {field_name} '{date_str}'. Expected format: YYYY-MM-DD."
        ) from err


@dataclass
class Task:
    """Represents a single tracked task with strict field validation."""

    task_id: str
    title: str
    category: str
    priority: str
    status: str
    created_date: str
    due_date: str
    completed_date: Optional[str] = None
    estimated_hours: float = 1.0
    actual_hours: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforce all domain, type, and boundary constraints."""
        if not isinstance(self.title, str) or not self.title.strip():
            raise TaskValidationError("Task title cannot be empty or whitespace.")
        self.title = self.title.strip()
        if len(self.title) < 3 or len(self.title) > 100:
            raise TaskValidationError(
                f"Task title length ({len(self.title)}) must be between 3 and 100 characters."
            )

        if self.category not in VALID_CATEGORIES:
            raise TaskValidationError(
                f"Invalid category '{self.category}'. Allowed: {', '.join(VALID_CATEGORIES)}."
            )

        if self.priority not in VALID_PRIORITIES:
            raise TaskValidationError(
                f"Invalid priority '{self.priority}'. Allowed: {', '.join(VALID_PRIORITIES)}."
            )

        if self.status not in VALID_STATUSES:
            raise TaskValidationError(
                f"Invalid status '{self.status}'. Allowed: {', '.join(VALID_STATUSES)}."
            )

        created_dt = parse_iso_date(self.created_date, "created_date")
        due_dt = parse_iso_date(self.due_date, "due_date")
        if due_dt < created_dt:
            raise TaskValidationError(
                f"due_date ({self.due_date}) cannot precede created_date ({self.created_date})."
            )

        if self.completed_date is not None:
            comp_dt = parse_iso_date(self.completed_date, "completed_date")
            if comp_dt < created_dt:
                raise TaskValidationError(
                    f"completed_date ({self.completed_date}) cannot precede created_date ({self.created_date})."
                )

        try:
            self.estimated_hours = round(float(self.estimated_hours), 2)
            self.actual_hours = round(float(self.actual_hours), 2)
        except (TypeError, ValueError) as err:
            raise TaskValidationError("Estimated and actual hours must be numeric.") from err

        if self.estimated_hours < 0.25 or self.estimated_hours > 200.0:
            raise TaskValidationError(
                f"estimated_hours ({self.estimated_hours}) must be between 0.25 and 200.0."
            )
        if self.actual_hours < 0.0 or self.actual_hours > 500.0:
            raise TaskValidationError(
                f"actual_hours ({self.actual_hours}) must be between 0.0 and 500.0."
            )

    def refresh_overdue_status(self, reference_date: Optional[date] = None) -> None:
        """Automatically mark non-completed tasks past due_date as Overdue."""
        ref = reference_date or date.today()
        due_dt = parse_iso_date(self.due_date, "due_date")
        if self.status != "Completed" and due_dt < ref:
            self.status = "Overdue"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Task":
        required_keys = {
            "task_id",
            "title",
            "category",
            "priority",
            "status",
            "created_date",
            "due_date",
        }
        missing = required_keys - set(raw.keys())
        if missing:
            raise TaskValidationError(f"Missing required task fields: {sorted(missing)}")
        return cls(
            task_id=str(raw["task_id"]),
            title=str(raw["title"]),
            category=str(raw["category"]),
            priority=str(raw["priority"]),
            status=str(raw["status"]),
            created_date=str(raw["created_date"]),
            due_date=str(raw["due_date"]),
            completed_date=raw.get("completed_date"),
            estimated_hours=float(raw.get("estimated_hours", 1.0)),
            actual_hours=float(raw.get("actual_hours", 0.0)),
        )


# ==============================================================================
# PERSISTENCE ENGINE (Phase 2 & Phase 4 Fault Tolerance)
# ==============================================================================


class StorageEngine:
    """Handles safe JSON persistence, corruption backup, and CSV export."""

    def __init__(self, filepath: str = DEFAULT_DATA_FILE) -> None:
        self.filepath = Path(filepath)

    def load_tasks(self) -> Tuple[List[Task], Optional[str]]:
        """
        Load tasks from JSON file.
        Returns (tasks_list, warning_message_if_recovered).
        """
        if not self.filepath.exists():
            return [], None

        try:
            content = self.filepath.read_text(encoding="utf-8")
            if not content.strip():
                return [], None
            payload = json.loads(content)
            if not isinstance(payload, dict) or "tasks" not in payload:
                raise StorageCorruptedError("JSON root must contain a 'tasks' list.")
            tasks = [Task.from_dict(item) for item in payload["tasks"]]
            return tasks, None
        except (json.JSONDecodeError, StorageCorruptedError, TaskValidationError) as err:
            backup_path = self.filepath.with_suffix(self.filepath.suffix + ".bak")
            shutil.copy2(self.filepath, backup_path)
            self.save_tasks([])
            warning = (
                f"Corrupted storage detected ({err}). Backed up to '{backup_path.name}' "
                "and initialized a clean datastore."
            )
            return [], warning

    def save_tasks(self, tasks: List[Task]) -> None:
        """Atomically persist task records to JSON."""
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_records": len(tasks),
            "tasks": [t.to_dict() for t in tasks],
        }
        tmp_file = self.filepath.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_file.replace(self.filepath)


# ==============================================================================
# TASK MANAGER: CRUD, SEARCH & DISPLAY (Phase 2)
# ==============================================================================


class TaskManager:
    """Core service layer orchestrating task operations and business rules."""

    def __init__(
        self,
        storage_path: str = DEFAULT_DATA_FILE,
        reference_date: Optional[date] = None,
    ) -> None:
        self.storage = StorageEngine(storage_path)
        self.reference_date = reference_date or date.today()
        self.tasks, self.startup_warning = self.storage.load_tasks()
        for task in self.tasks:
            task.refresh_overdue_status(self.reference_date)

    def _next_id(self) -> str:
        max_num = 0
        for task in self.tasks:
            if task.task_id.startswith("TSK-"):
                try:
                    num = int(task.task_id.split("-")[1])
                    max_num = max(max_num, num)
                except (IndexError, ValueError):
                    continue
        return f"TSK-{max_num + 1:03d}"

    def add_task(
        self,
        title: str,
        category: str,
        priority: str,
        due_date: str,
        estimated_hours: float,
        created_date: Optional[str] = None,
        status: str = "Pending",
        actual_hours: float = 0.0,
        completed_date: Optional[str] = None,
    ) -> Task:
        c_date = created_date or self.reference_date.strftime("%Y-%m-%d")
        if status == "Completed" and completed_date is None:
            completed_date = self.reference_date.strftime("%Y-%m-%d")

        task = Task(
            task_id=self._next_id(),
            title=title,
            category=category,
            priority=priority,
            status=status,
            created_date=c_date,
            due_date=due_date,
            completed_date=completed_date,
            estimated_hours=estimated_hours,
            actual_hours=actual_hours,
        )
        task.refresh_overdue_status(self.reference_date)
        self.tasks.append(task)
        self.storage.save_tasks(self.tasks)
        return task

    def get_task(self, task_id: str) -> Task:
        normalized = task_id.strip().upper()
        for task in self.tasks:
            if task.task_id == normalized:
                return task
        raise TaskNotFoundError(f"Task ID '{task_id}' not found.")

    def update_task(
        self,
        task_id: str,
        title: Optional[str] = None,
        category: Optional[str] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
        due_date: Optional[str] = None,
        estimated_hours: Optional[float] = None,
        actual_hours: Optional[float] = None,
        completed_date: Optional[str] = None,
    ) -> Task:
        task = self.get_task(task_id)

        candidate = Task.from_dict(task.to_dict())
        if title is not None:
            candidate.title = title
        if category is not None:
            candidate.category = category
        if priority is not None:
            candidate.priority = priority
        if due_date is not None:
            candidate.due_date = due_date
        if estimated_hours is not None:
            candidate.estimated_hours = estimated_hours
        if actual_hours is not None:
            candidate.actual_hours = actual_hours
        if status is not None:
            candidate.status = status
            if status == "Completed" and candidate.completed_date is None:
                candidate.completed_date = completed_date or self.reference_date.strftime(
                    "%Y-%m-%d"
                )
            elif status != "Completed":
                candidate.completed_date = None
        if completed_date is not None and candidate.status == "Completed":
            candidate.completed_date = completed_date

        candidate.validate()
        candidate.refresh_overdue_status(self.reference_date)

        idx = self.tasks.index(task)
        self.tasks[idx] = candidate
        self.storage.save_tasks(self.tasks)
        return candidate

    def delete_task(self, task_id: str) -> Task:
        task = self.get_task(task_id)
        self.tasks.remove(task)
        self.storage.save_tasks(self.tasks)
        return task

    def search_tasks(
        self,
        keyword: Optional[str] = None,
        category: Optional[str] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Task]:
        results = list(self.tasks)
        if keyword and keyword.strip():
            kw = keyword.strip().lower()
            results = [
                t for t in results if kw in t.title.lower() or kw in t.task_id.lower()
            ]
        if category:
            results = [t for t in results if t.category.lower() == category.strip().lower()]
        if priority:
            results = [t for t in results if t.priority.lower() == priority.strip().lower()]
        if status:
            results = [t for t in results if t.status.lower() == status.strip().lower()]

        return sorted(
            results,
            key=lambda t: (-PRIORITY_WEIGHTS[t.priority], t.due_date, t.task_id),
        )

    def seed_sample_records(self) -> List[Task]:
        """Populate 10 realistic sample tasks for demonstration and reporting."""
        self.tasks = []
        samples = [
            ("Finalize Q4 Architecture Specification", "Work", "Critical", "Completed", "2026-11-10", "2026-11-14", "2026-11-13", 6.0, 5.5),
            ("Complete Pandas Data Analysis Module", "Study", "High", "Completed", "2026-11-11", "2026-11-16", "2026-11-16", 4.0, 4.5),
            ("Monthly Budget & Tax Reconciliation", "Finance", "High", "Completed", "2026-11-12", "2026-11-18", "2026-11-19", 2.5, 3.0),
            ("5K Morning Run & Mobility Routine", "Health", "Medium", "Completed", "2026-11-14", "2026-11-17", "2026-11-17", 1.5, 1.5),
            ("Implement REST API Authentication Tests", "Work", "Critical", "Completed", "2026-11-15", "2026-11-20", "2026-11-19", 5.0, 4.5),
            ("Read Research Paper on Time-Series Forecasting", "Study", "Medium", "Completed", "2026-11-17", "2026-11-22", "2026-11-21", 3.0, 2.5),
            ("Renew Annual Cloud Server & Domain", "Personal", "Low", "Completed", "2026-11-18", "2026-11-23", "2026-11-22", 1.0, 1.0),
            ("Database Query Optimization Sprint", "Work", "High", "In Progress", "2026-11-20", "2026-11-28", None, 8.0, 4.0),
            ("Prepare Capstone Project Slide Deck", "Study", "Critical", "Pending", "2026-11-22", "2026-11-30", None, 4.0, 0.0),
            ("Schedule Annual Dental Checkup", "Health", "Low", "Pending", "2026-11-10", "2026-11-20", None, 1.5, 0.0),
        ]
        for title, cat, prio, st, c_dt, d_dt, comp_dt, est, act in samples:
            self.add_task(
                title=title,
                category=cat,
                priority=prio,
                status=st,
                created_date=c_dt,
                due_date=d_dt,
                completed_date=comp_dt,
                estimated_hours=est,
                actual_hours=act,
            )
        return self.tasks

    @staticmethod
    def format_task_table(tasks: List[Task]) -> str:
        """Render a clean, aligned ASCII table of tasks."""
        if not tasks:
            return "  [No matching tasks found.]"

        header = (
            f"{'ID':<8} | {'Title':<38} | {'Category':<8} | {'Priority':<8} | "
            f"{'Status':<11} | {'Due Date':<10} | {'Est/Act (h)':<11}"
        )
        sep = "-" * len(header)
        lines = [sep, header, sep]
        for t in tasks:
            short_title = (t.title[:35] + "...") if len(t.title) > 38 else t.title
            hrs = f"{t.estimated_hours:.1f}/{t.actual_hours:.1f}"
            lines.append(
                f"{t.task_id:<8} | {short_title:<38} | {t.category:<8} | {t.priority:<8} | "
                f"{t.status:<11} | {t.due_date:<10} | {hrs:<11}"
            )
        lines.append(sep)
        return "\n".join(lines)


# ==============================================================================
# PRODUCTIVITY ANALYTICS & VISUALIZATION (Phase 3)
# ==============================================================================


class ProductivityAnalyzer:
    """Performs Pandas data aggregation and generates Matplotlib charts."""

    def __init__(self, tasks: List[Task]) -> None:
        self.tasks = tasks
        self.df = self._build_dataframe()

    def _build_dataframe(self) -> pd.DataFrame:
        if not self.tasks:
            return pd.DataFrame(
                columns=[
                    "task_id",
                    "title",
                    "category",
                    "priority",
                    "status",
                    "created_date",
                    "due_date",
                    "completed_date",
                    "estimated_hours",
                    "actual_hours",
                    "is_completed",
                    "on_time",
                ]
            )
        df = pd.DataFrame([t.to_dict() for t in self.tasks])
        df["is_completed"] = df["status"] == "Completed"
        df["on_time"] = df.apply(
            lambda r: bool(
                r["is_completed"]
                and pd.notna(r["completed_date"])
                and str(r["completed_date"]) <= str(r["due_date"])
            ),
            axis=1,
        )
        return df

    def compute_summary(self) -> Dict[str, Any]:
        """Calculate core KPIs, category metrics, priority metrics, and daily trends."""
        total = len(self.df)
        if total == 0:
            return {
                "total_tasks": 0,
                "completed_tasks": 0,
                "in_progress_tasks": 0,
                "pending_tasks": 0,
                "overdue_tasks": 0,
                "completion_rate": 0.0,
                "on_time_rate": 0.0,
                "total_est_hours": 0.0,
                "total_act_hours": 0.0,
                "estimation_accuracy": 0.0,
                "productivity_score": 0.0,
                "category_df": pd.DataFrame(),
                "priority_df": pd.DataFrame(),
                "trend_df": pd.DataFrame(),
                "insights": ["No tasks available yet. Add tasks to generate insights."],
            }

        completed = int((self.df["status"] == "Completed").sum())
        in_progress = int((self.df["status"] == "In Progress").sum())
        pending = int((self.df["status"] == "Pending").sum())
        overdue = int((self.df["status"] == "Overdue").sum())

        completion_rate = round((completed / total) * 100, 1)
        on_time_count = int(self.df["on_time"].sum())
        on_time_rate = round((on_time_count / completed) * 100, 1) if completed > 0 else 0.0

        total_est = round(float(self.df["estimated_hours"].sum()), 2)
        total_act = round(float(self.df["actual_hours"].sum()), 2)

        comp_df = self.df[self.df["is_completed"]]
        if not comp_df.empty and comp_df["estimated_hours"].sum() > 0:
            comp_est = float(comp_df["estimated_hours"].sum())
            comp_act = float(comp_df["actual_hours"].sum())
            est_accuracy = round(max(0.0, (1.0 - abs(comp_act - comp_est) / comp_est)) * 100, 1)
        else:
            est_accuracy = 0.0

        productivity_score = round(
            0.50 * completion_rate + 0.30 * on_time_rate + 0.20 * est_accuracy, 1
        )

        cat_df = (
            self.df.groupby("category", as_index=False)
            .agg(
                total_tasks=("task_id", "count"),
                completed=("is_completed", "sum"),
                est_hours=("estimated_hours", "sum"),
                act_hours=("actual_hours", "sum"),
            )
            .sort_values(by="total_tasks", ascending=False)
        )
        cat_df["completion_rate"] = (cat_df["completed"] / cat_df["total_tasks"] * 100).round(1)

        prio_order = {p: i for i, p in enumerate(VALID_PRIORITIES)}
        prio_df = (
            self.df.groupby("priority", as_index=False)
            .agg(
                total_tasks=("task_id", "count"),
                completed=("is_completed", "sum"),
                est_hours=("estimated_hours", "sum"),
                act_hours=("actual_hours", "sum"),
            )
        )
        prio_df["sort_key"] = prio_df["priority"].map(prio_order)
        prio_df = prio_df.sort_values("sort_key").drop(columns=["sort_key"])
        prio_df["completion_rate"] = (prio_df["completed"] / prio_df["total_tasks"] * 100).round(1)

        if not comp_df.empty:
            trend_df = (
                comp_df.groupby("completed_date", as_index=False)
                .agg(completed_count=("task_id", "count"), hours_logged=("actual_hours", "sum"))
                .sort_values("completed_date")
            )
            trend_df["cumulative_completed"] = trend_df["completed_count"].cumsum()
        else:
            trend_df = pd.DataFrame(
                columns=["completed_date", "completed_count", "hours_logged", "cumulative_completed"]
            )

        insights: List[str] = []
        top_cat = cat_df.iloc[0]
        insights.append(
            f"Highest workload category is '{top_cat['category']}' ({int(top_cat['total_tasks'])} tasks, "
            f"{top_cat['act_hours']:.1f}h logged)."
        )
        insights.append(
            f"Overall completion stands at {completion_rate}% with {on_time_rate}% on-time delivery "
            f"and {est_accuracy}% time-estimation accuracy."
        )
        if overdue > 0:
            insights.append(
                f"Action required: {overdue} task(s) are currently Overdue and need immediate rescheduling."
            )
        else:
            insights.append("Zero overdue tasks—schedule adherence is healthy.")

        return {
            "total_tasks": total,
            "completed_tasks": completed,
            "in_progress_tasks": in_progress,
            "pending_tasks": pending,
            "overdue_tasks": overdue,
            "completion_rate": completion_rate,
            "on_time_rate": on_time_rate,
            "total_est_hours": total_est,
            "total_act_hours": total_act,
            "estimation_accuracy": est_accuracy,
            "productivity_score": productivity_score,
            "category_df": cat_df,
            "priority_df": prio_df,
            "trend_df": trend_df,
            "insights": insights,
        }

    def export_csv_summary(self, csv_path: str = DEFAULT_CSV_FILE) -> str:
        """Export category productivity breakdown to CSV."""
        summary = self.compute_summary()
        cat_df = summary["category_df"]
        out_path = Path(csv_path)
        cat_df.to_csv(out_path, index=False)
        return str(out_path)

    def generate_charts(self, chart_path: str = DEFAULT_CHART_FILE) -> str:
        """Create a 4-panel Matplotlib productivity dashboard saved at 300 DPI."""
        summary = self.compute_summary()
        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
        fig.suptitle(
            f"TaskFlow Pro — Productivity Analytics Dashboard (Score: {summary['productivity_score']}/100)",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )

        # Panel 1: Status Distribution (Donut Chart)
        ax1 = axes[0, 0]
        status_labels = ["Completed", "In Progress", "Pending", "Overdue"]
        status_counts = [
            summary["completed_tasks"],
            summary["in_progress_tasks"],
            summary["pending_tasks"],
            summary["overdue_tasks"],
        ]
        status_colors = ["#2E8B57", "#3B82F6", "#F59E0B", "#DC2626"]
        non_zero = [(l, c, col) for l, c, col in zip(status_labels, status_counts, status_colors) if c > 0]
        if non_zero:
            labels, counts, colors = zip(*non_zero)
            wedges, texts, autotexts = ax1.pie(
                counts,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=140,
                pctdistance=0.78,
                wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
            )
            for autotext in autotexts:
                autotext.set_color("white")
                autotext.set_fontweight("bold")
                autotext.set_fontsize(9)
        else:
            ax1.text(0.5, 0.5, "No Task Data", ha="center", va="center", fontsize=11)
        ax1.set_title("1. Task Status Breakdown", fontsize=11.5, fontweight="bold", pad=10)

        # Panel 2: Category Task Volume & Completed Count
        ax2 = axes[0, 1]
        cat_df = summary["category_df"]
        if not cat_df.empty:
            x = range(len(cat_df))
            width = 0.36
            bars1 = ax2.bar(
                [i - width / 2 for i in x],
                cat_df["total_tasks"],
                width,
                label="Total Tasks",
                color="#64748B",
            )
            bars2 = ax2.bar(
                [i + width / 2 for i in x],
                cat_df["completed"],
                width,
                label="Completed",
                color="#2E8B57",
            )
            ax2.set_xticks(list(x))
            ax2.set_xticklabels(cat_df["category"], fontsize=9.5)
            ax2.set_ylabel("Number of Tasks")
            ax2.set_ylim(0, max(cat_df["total_tasks"]) + 0.8)
            ax2.legend(frameon=True, fontsize=9)
            ax2.grid(axis="y", linestyle="--", alpha=0.4)
            for bar in list(bars1) + list(bars2):
                h = bar.get_height()
                ax2.annotate(
                    f"{int(h)}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                )
        ax2.set_title("2. Tasks by Category (Total vs. Completed)", fontsize=11.5, fontweight="bold", pad=10)

        # Panel 3: Estimated vs. Actual Hours by Priority
        ax3 = axes[1, 0]
        prio_df = summary["priority_df"]
        if not prio_df.empty:
            x = range(len(prio_df))
            width = 0.36
            b_est = ax3.bar(
                [i - width / 2 for i in x],
                prio_df["est_hours"],
                width,
                label="Estimated Hours",
                color="#0EA5E9",
            )
            b_act = ax3.bar(
                [i + width / 2 for i in x],
                prio_df["act_hours"],
                width,
                label="Actual Hours",
                color="#8B5CF6",
            )
            ax3.set_xticks(list(x))
            ax3.set_xticklabels(prio_df["priority"], fontsize=9.5)
            ax3.set_ylabel("Hours")
            ax3.set_ylim(0, max(prio_df["est_hours"].max(), prio_df["act_hours"].max()) + 3.0)
            ax3.legend(frameon=True, fontsize=9)
            ax3.grid(axis="y", linestyle="--", alpha=0.4)
            for bar in list(b_est) + list(b_act):
                h = bar.get_height()
                ax3.annotate(
                    f"{h:.1f}h",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax3.set_title("3. Planned vs. Actual Effort by Priority", fontsize=11.5, fontweight="bold", pad=10)

        # Panel 4: Cumulative Task Completion Trend
        ax4 = axes[1, 1]
        trend_df = summary["trend_df"]
        if not trend_df.empty:
            ax4.plot(
                trend_df["completed_date"],
                trend_df["cumulative_completed"],
                marker="o",
                linewidth=2.4,
                color="#2563EB",
                label="Cumulative Completed",
            )
            ax4.bar(
                trend_df["completed_date"],
                trend_df["completed_count"],
                alpha=0.25,
                color="#2563EB",
                label="Daily Completions",
            )
            ax4.set_ylabel("Completed Tasks")
            ax4.set_ylim(0, trend_df["cumulative_completed"].max() + 2.2)
            ax4.tick_params(axis="x", rotation=25, labelsize=8.5)
            ax4.legend(frameon=True, fontsize=9)
            ax4.grid(True, linestyle="--", alpha=0.4)
            for _, row in trend_df.iterrows():
                ax4.annotate(
                    f"{int(row['cumulative_completed'])}",
                    xy=(row["completed_date"], row["cumulative_completed"]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
        else:
            ax4.text(0.5, 0.5, "No Completed Tasks Yet", ha="center", va="center", fontsize=11)
        ax4.set_title("4. Cumulative Task Completion Trend", fontsize=11.5, fontweight="bold", pad=10)

        plt.tight_layout(rect=[0, 0.02, 1, 0.94])
        out_path = Path(chart_path)
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        return str(out_path)

    def format_report(self) -> str:
        """Return a formatted text summary of all Pandas metrics."""
        s = self.compute_summary()
        lines = [
            "=" * 76,
            "PRODUCTIVITY ANALYTICS SUMMARY (PANDAS ENGINE)",
            "=" * 76,
            f"  Total Tasks           : {s['total_tasks']}",
            f"  Completed / In-Prog   : {s['completed_tasks']} / {s['in_progress_tasks']}",
            f"  Pending / Overdue     : {s['pending_tasks']} / {s['overdue_tasks']}",
            f"  Completion Rate       : {s['completion_rate']}%",
            f"  On-Time Delivery Rate : {s['on_time_rate']}%",
            f"  Estimated vs Actual   : {s['total_est_hours']}h planned vs {s['total_act_hours']}h logged",
            f"  Estimation Accuracy   : {s['estimation_accuracy']}%",
            f"  Productivity Index    : {s['productivity_score']} / 100.0",
            "-" * 76,
            "CATEGORY BREAKDOWN:",
        ]
        if not s["category_df"].empty:
            lines.append(s["category_df"].to_string(index=False))
        lines.append("-" * 76)
        lines.append("PRIORITY BREAKDOWN:")
        if not s["priority_df"].empty:
            lines.append(s["priority_df"].to_string(index=False))
        lines.append("-" * 76)
        lines.append("AUTOMATED INSIGHTS:")
        for insight in s["insights"]:
            lines.append(f"  * {insight}")
        lines.append("=" * 76)
        return "\n".join(lines)


# ==============================================================================
# AUTOMATED TEST & EXCEPTION HANDLING SUITE (Phase 4)
# ==============================================================================


def run_automated_tests() -> Tuple[bool, str]:
    """
    Execute 12 test cases covering valid inputs, invalid inputs, boundary conditions,
    and JSON corruption recovery inside an isolated temporary directory.
    """
    results: List[Tuple[str, str, str, bool]] = []
    ref_day = date(2026, 11, 26)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test_tasks.json")
        mgr = TaskManager(storage_path=db_file, reference_date=ref_day)

        # TC-01: Valid task creation
        try:
            t1 = mgr.add_task("Design Database Schema", "Work", "Critical", "2026-11-30", 5.0)
            passed = t1.task_id == "TSK-001" and t1.status == "Pending"
            results.append(("TC-01", "Valid", "Create standard task", passed))
        except Exception:
            results.append(("TC-01", "Valid", "Create standard task", False))

        # TC-02: Valid update & completion timestamping
        try:
            t1_upd = mgr.update_task("TSK-001", status="Completed", actual_hours=4.5)
            passed = t1_upd.status == "Completed" and t1_upd.completed_date == "2026-11-26"
            results.append(("TC-02", "Valid", "Complete task & auto-set date", passed))
        except Exception:
            results.append(("TC-02", "Valid", "Complete task & auto-set date", False))

        # TC-03: Search & filter functionality
        try:
            mgr.add_task("Read Linear Algebra Notes", "Study", "Medium", "2026-11-29", 2.0)
            found = mgr.search_tasks(keyword="Linear", category="Study")
            passed = len(found) == 1 and found[0].task_id == "TSK-002"
            results.append(("TC-03", "Valid", "Search by keyword & category", passed))
        except Exception:
            results.append(("TC-03", "Valid", "Search by keyword & category", False))

        # TC-04: Persistence reload & Pandas KPI verification
        try:
            reloaded = TaskManager(storage_path=db_file, reference_date=ref_day)
            analyzer = ProductivityAnalyzer(reloaded.tasks)
            summary = analyzer.compute_summary()
            passed = summary["total_tasks"] == 2 and summary["completion_rate"] == 50.0
            results.append(("TC-04", "Valid", "JSON reload & Pandas KPI accuracy", passed))
        except Exception:
            results.append(("TC-04", "Valid", "JSON reload & Pandas KPI accuracy", False))

        # TC-05: Invalid empty/whitespace title
        try:
            mgr.add_task("   ", "Work", "High", "2026-11-30", 2.0)
            results.append(("TC-05", "Invalid", "Reject whitespace-only title", False))
        except TaskValidationError:
            results.append(("TC-05", "Invalid", "Reject whitespace-only title", True))

        # TC-06: Invalid category & priority
        try:
            mgr.add_task("Play Video Games", "Entertainment", "Urgent", "2026-11-30", 2.0)
            results.append(("TC-06", "Invalid", "Reject unknown category/priority", False))
        except TaskValidationError:
            results.append(("TC-06", "Invalid", "Reject unknown category/priority", True))

        # TC-07: Invalid date format & due_date before created_date
        try:
            mgr.add_task("Backdated Task", "Work", "Low", "2026-11-01", 1.0, created_date="2026-11-26")
            results.append(("TC-07", "Invalid", "Reject due_date < created_date", False))
        except TaskValidationError:
            results.append(("TC-07", "Invalid", "Reject due_date < created_date", True))

        # TC-08: Non-existent task ID lookup
        try:
            mgr.delete_task("TSK-999")
            results.append(("TC-08", "Invalid", "Raise TaskNotFoundError on TSK-999", False))
        except TaskNotFoundError:
            results.append(("TC-08", "Invalid", "Raise TaskNotFoundError on TSK-999", True))

        # TC-09: Boundary title length (2 chars rejected, 3 chars and 100 chars accepted)
        try:
            rejected_short = False
            try:
                mgr.add_task("AB", "Work", "Low", "2026-11-30", 1.0)
            except TaskValidationError:
                rejected_short = True
            t_min = mgr.add_task("ABC", "Work", "Low", "2026-11-30", 1.0)
            t_max = mgr.add_task("X" * 100, "Work", "Low", "2026-11-30", 1.0)
            passed = rejected_short and len(t_min.title) == 3 and len(t_max.title) == 100
            results.append(("TC-09", "Boundary", "Title length bounds (2 vs 3 & 100)", passed))
        except Exception:
            results.append(("TC-09", "Boundary", "Title length bounds (2 vs 3 & 100)", False))

        # TC-10: Boundary hours (0.0 rejected, 0.25 and 200.0 accepted)
        try:
            rejected_zero = False
            try:
                mgr.add_task("Zero Hour Task", "Work", "Low", "2026-11-30", 0.0)
            except TaskValidationError:
                rejected_zero = True
            t_lo = mgr.add_task("Quarter Hour Task", "Work", "Low", "2026-11-30", 0.25)
            t_hi = mgr.add_task("Max Effort Project", "Work", "Low", "2026-11-30", 200.0)
            passed = rejected_zero and t_lo.estimated_hours == 0.25 and t_hi.estimated_hours == 200.0
            results.append(("TC-10", "Boundary", "Estimated hours bounds (0 vs 0.25-200)", passed))
        except Exception:
            results.append(("TC-10", "Boundary", "Estimated hours bounds (0 vs 0.25-200)", False))

        # TC-11: Empty dataset analytics & chart safety
        try:
            empty_analyzer = ProductivityAnalyzer([])
            empty_summary = empty_analyzer.compute_summary()
            empty_chart = os.path.join(tmpdir, "empty_chart.png")
            empty_analyzer.generate_charts(empty_chart)
            passed = empty_summary["completion_rate"] == 0.0 and os.path.exists(empty_chart)
            results.append(("TC-11", "Boundary", "Empty dataset zero-division safety", passed))
        except Exception:
            results.append(("TC-11", "Boundary", "Empty dataset zero-division safety", False))

        # TC-12: Corrupted JSON file automatic backup & recovery
        try:
            corrupt_path = os.path.join(tmpdir, "corrupt.json")
            Path(corrupt_path).write_text("{broken_json: [1, 2,", encoding="utf-8")
            recovered_mgr = TaskManager(storage_path=corrupt_path, reference_date=ref_day)
            backup_exists = os.path.exists(corrupt_path + ".bak")
            passed = (
                recovered_mgr.tasks == []
                and recovered_mgr.startup_warning is not None
                and backup_exists
            )
            results.append(("TC-12", "Boundary", "Corrupt JSON backup & recovery", passed))
        except Exception:
            results.append(("TC-12", "Boundary", "Corrupt JSON backup & recovery", False))

    lines = [
        "=" * 76,
        "AUTOMATED VERIFICATION & EXCEPTION TEST REPORT (PHASE 4)",
        "=" * 76,
        f"{'Test ID':<8} | {'Type':<10} | {'Scenario':<40} | {'Result':<8}",
        "-" * 76,
    ]
    for tc_id, tc_type, desc, ok in results:
        status_str = "PASS" if ok else "FAIL"
        lines.append(f"{tc_id:<8} | {tc_type:<10} | {desc:<40} | {status_str:<8}")
    lines.append("-" * 76)
    passed_count = sum(1 for r in results if r[3])
    lines.append(f"SUMMARY: {passed_count}/{len(results)} Test Cases Passed.")
    lines.append("=" * 76)
    return passed_count == len(results), "\n".join(lines)


# ==============================================================================
# CLI CONTROLLER & EXECUTION MODES (Phase 2 & Phase 5)
# ==============================================================================


def run_demo_mode(reference_date: date) -> None:
    """Execute complete end-to-end pipeline and print trace outputs."""
    print("\n" + "=" * 76)
    print("TASKFLOW PRO — AUTOMATED END-TO-END DEMONSTRATION")
    print("=" * 76)

    mgr = TaskManager(storage_path=DEFAULT_DATA_FILE, reference_date=reference_date)
    mgr.seed_sample_records()
    print(f"[1/4] Seeded {len(mgr.tasks)} sample records into '{DEFAULT_DATA_FILE}'.\n")

    print("[2/4] Current Task Registry (Sorted by Priority & Due Date):")
    print(mgr.format_task_table(mgr.search_tasks()))
    print()

    analyzer = ProductivityAnalyzer(mgr.tasks)
    print("[3/4] Running Pandas Productivity Analytics & Exporting Artifacts...")
    print(analyzer.format_report())
    csv_out = analyzer.export_csv_summary(DEFAULT_CSV_FILE)
    chart_out = analyzer.generate_charts(DEFAULT_CHART_FILE)
    print(f"  -> Exported CSV Summary : {csv_out}")
    print(f"  -> Exported PNG Charts  : {chart_out}\n")

    print("[4/4] Running Automated Validation & Exception Handling Suite...")
    _, test_report = run_automated_tests()
    print(test_report)


def run_interactive_cli() -> None:
    """Interactive terminal menu for full user-driven task management."""
    mgr = TaskManager(storage_path=DEFAULT_DATA_FILE)
    if mgr.startup_warning:
        print(f"\n[WARNING] {mgr.startup_warning}")

    menu = """
====================================================================
  TASKFLOW PRO — TASK & PRODUCTIVITY TRACKING SYSTEM
====================================================================
  1. Add New Task
  2. View All Tasks
  3. Update Task (Status / Hours / Details)
  4. Delete Task
  5. Search & Filter Tasks
  6. Generate Productivity Analytics (Pandas Summary + CSV)
  7. Generate Productivity Charts (Matplotlib PNG Dashboard)
  8. Seed 10 Sample Records (Demo Dataset)
  9. Run Automated Exception & Boundary Test Suite
  0. Exit
===================================================================="""

    while True:
        print(menu)
        choice = input("Select an option (0-9): ").strip()

        try:
            if choice == "1":
                title = input("  Title (3-100 chars): ")
                category = input(f"  Category {VALID_CATEGORIES}: ").strip().title()
                priority = input(f"  Priority {VALID_PRIORITIES}: ").strip().title()
                due_date = input("  Due Date (YYYY-MM-DD): ").strip()
                est_hours = float(input("  Estimated Hours (0.25-200): ").strip())
                task = mgr.add_task(title, category, priority, due_date, est_hours)
                print(f"  [SUCCESS] Created {task.task_id}: '{task.title}' (Status: {task.status})")

            elif choice == "2":
                print(mgr.format_task_table(mgr.search_tasks()))

            elif choice == "3":
                tid = input("  Enter Task ID (e.g., TSK-001): ").strip()
                existing = mgr.get_task(tid)
                print(f"  Current: {existing.title} | Status={existing.status} | Actual={existing.actual_hours}h")
                new_status = input(f"  New Status {VALID_STATUSES} (Enter to skip): ").strip()
                new_act = input("  Actual Hours Logged (Enter to skip): ").strip()
                upd = mgr.update_task(
                    tid,
                    status=new_status.title() if new_status else None,
                    actual_hours=float(new_act) if new_act else None,
                )
                print(f"  [SUCCESS] Updated {upd.task_id} -> Status: {upd.status}, Actual: {upd.actual_hours}h")

            elif choice == "4":
                tid = input("  Enter Task ID to delete: ").strip()
                removed = mgr.delete_task(tid)
                print(f"  [SUCCESS] Deleted {removed.task_id}: '{removed.title}'")

            elif choice == "5":
                kw = input("  Keyword (Enter to skip): ").strip() or None
                cat = input(f"  Category {VALID_CATEGORIES} (Enter to skip): ").strip() or None
                prio = input(f"  Priority {VALID_PRIORITIES} (Enter to skip): ").strip() or None
                matches = mgr.search_tasks(keyword=kw, category=cat, priority=prio)
                print(mgr.format_task_table(matches))

            elif choice == "6":
                analyzer = ProductivityAnalyzer(mgr.tasks)
                print(analyzer.format_report())
                csv_file = analyzer.export_csv_summary(DEFAULT_CSV_FILE)
                print(f"  [SUCCESS] Saved CSV report to '{csv_file}'.")

            elif choice == "7":
                analyzer = ProductivityAnalyzer(mgr.tasks)
                chart_file = analyzer.generate_charts(DEFAULT_CHART_FILE)
                print(f"  [SUCCESS] Saved 4-panel visualization to '{chart_file}'.")

            elif choice == "8":
                mgr.seed_sample_records()
                print(f"  [SUCCESS] Seeded {len(mgr.tasks)} sample records into '{DEFAULT_DATA_FILE}'.")

            elif choice == "9":
                _, report = run_automated_tests()
                print(report)

            elif choice == "0":
                print("Exiting TaskFlow Pro. Goodbye!")
                break

            else:
                print("  [ERROR] Invalid menu option. Choose a number between 0 and 9.")

        except (TaskTrackerError, ValueError) as err:
            print(f"  [HANDLED ERROR] {err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TaskFlow Pro — Task & Productivity Tracker")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Seed sample records, run Pandas analytics, generate charts, and execute tests.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the 12-case automated validation and exception handling suite.",
    )
    args = parser.parse_args()

    if args.test:
        ok, report = run_automated_tests()
        print(report)
        sys.exit(0 if ok else 1)
    elif args.demo:
        run_demo_mode(reference_date=date(2026, 11, 26))
    else:
        run_interactive_cli()


if __name__ == "__main__":
    main()
