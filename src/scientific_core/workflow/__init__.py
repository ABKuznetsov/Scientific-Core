"""Ordered DAG composition for trusted local application steps."""

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from ..tasks import Status, TaskManager


@dataclass(frozen=True, slots=True)
class Step:
    task_id: str
    dependencies: tuple[str, ...]
    invoke: Callable


class Workflow:
    def __init__(self, steps):
        self.steps = tuple(steps)
        self.tasks = TaskManager()
        for step in self.steps:
            if type(step.dependencies) is not tuple or not callable(step.invoke):
                raise TypeError("Expected immutable dependencies and a callable.")
            self.tasks.add(step.task_id, step.dependencies)
        self._results = {}

    def run(self, *, after_step=None):
        for step in self.steps:
            if self.tasks.get(step.task_id).status != Status.PENDING:
                continue
            if any(self.tasks.get(d).status != Status.SUCCEEDED for d in step.dependencies):
                self.tasks.cancel(step.task_id)
                if after_step is not None:
                    after_step(self.tasks.get(step.task_id))
                continue
            self.tasks.start(step.task_id)
            try:
                inputs = MappingProxyType({d: self._results[d] for d in step.dependencies})
                value = step.invoke(inputs)
            except Exception as error:
                if self.tasks.get(step.task_id).status == Status.RUNNING:
                    self.tasks.finish(step.task_id, error=error)
            else:
                if self.tasks.get(step.task_id).status == Status.RUNNING:
                    self.tasks.finish(step.task_id)
                    self._results[step.task_id] = value
            if after_step is not None:
                after_step(self.tasks.get(step.task_id))
        return MappingProxyType(dict(self._results))
