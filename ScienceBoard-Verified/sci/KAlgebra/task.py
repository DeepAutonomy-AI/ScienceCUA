import sys
import time
from typing import Dict, Union, Any

sys.dont_write_bytecode = True
from ..base import Task
from ..vm import VTask

from .kalgebra import RawManager, VMManager
from .transport import KAlgebraAPIError


class TaskMixin:
    def __init__(self) -> None:
        # this class is not independent: manager, evaluate, vlog needed
        raise

    @Task._config_handler
    def check_config(self, eval_item) -> None:
        assert eval_item["type"] in ("val", "var", "eqn")
        if "point_space" in eval_item:
            assert eval_item["type"] == "eqn"
            assert eval_item["point_space"] in ("native", "cartesian")
            assert isinstance(eval_item["key"], list)
            assert all(len(point) == 2 for point in eval_item["key"])
        single = (int, float, str)

        assert "key" in eval_item
        key = eval_item["key"]
        if not isinstance(key, str):
            assert isinstance(key, list)
            for item in key:
                assert isinstance(item, list)
                assert len(item) in (2, 3)
                for sub_item in item:
                    assert type(sub_item) in single

        assert "value" in eval_item
        value = eval_item["value"]
        if type(value) not in single:
            assert isinstance(value, dict)
            for sub_key, sub_value in value.items():
                assert isinstance(sub_key, str)
                assert type(sub_value) in (bool, str, int)

    def _tab(self: Union["RawTask", "VMTask"], index: int) -> bool:
        return self.manager.operate_tab(index)

    def _func_2d(self: Union["RawTask", "VMTask"], expr: str) -> bool:
        return self.manager.operate_func2d(expr)

    def _func_3d(self: Union["RawTask", "VMTask"], expr: str) -> bool:
        return self.manager.operate_func3d(expr)

    @staticmethod
    def is_near(left: Any, right: Any) -> bool:
        return abs(float(left) - float(right)) <= 1e-6

    def _eval_val(
        self: Union["RawTask", "VMTask"],
        eval_item: Dict[str, Any]
    ) -> bool:
        values = self.manager.status_vars()
        try:
            return TaskMixin.is_near(values[eval_item["key"]], eval_item["value"])
        except (KeyError, ValueError, TypeError, OverflowError):
            return False

    def _eval_var(
        self: Union["RawTask", "VMTask"],
        eval_item: Dict[str, Any]
    ) -> bool:
        vars = self.manager.status_vars()
        if eval_item["value"] == "#UNDEF":
            return eval_item["key"] not in vars
        else:
            return vars.get(eval_item["key"]) == eval_item["value"]

    def _eval_eqn(
        self: Union["RawTask", "VMTask"],
        eval_item: Dict[str, Any]
    ) -> bool:
        if eval_item["key"] == "#SIZE":
            size = len(self.manager.status_func([], dim=2))
            return size == eval_item["value"]

        # Existing tasks keep their native argument semantics (e.g. C-09 uses
        # q,r pairs). Geometric tasks can explicitly request Cartesian points.
        options = {"point_space": eval_item["point_space"]} if "point_space" in eval_item else {}
        eqns = self.manager.status_func(eval_item["key"], **options)
        return any([all([
            value == eqn.get(key)
            for key, value in eval_item["value"].items()
        ]) for eqn in eqns])

    def eval(self: Union["RawTask", "VMTask"]) -> bool:
        for eval_item in self.evaluate:
            eval_type = eval_item["type"]
            eval_func = getattr(self, f"_eval_{eval_type}")
            if not eval_func(eval_item):
                self.vlog.info(f"Evaluation failed at {eval_type} of {eval_item['key']}.")
                return False
        return True


class RawTask(Task, TaskMixin):
    def __init__(
        self,
        config_path: str,
        manager: RawManager,
        *args,
        **kwargs
    ) -> None:
        # to enable Pylance type checker
        assert isinstance(manager, RawManager)
        self.manager = manager

        super().__init__(config_path, manager, *args, **kwargs)
        self.check_config()

    @Task._stop_handler
    def eval(self) -> bool:
        # MRO: RawTask -> Task -> TaskMixin -> object
        return super(Task, self).eval()


class VMTask(VTask, TaskMixin):
    INITIAL_STATE_TIMEOUT = 30.0
    INITIAL_STATE_ATTEMPTS = 2

    def _initial_function_counts_valid(self) -> bool:
        expected = {dim: sum(item.get("func") == f"func_{dim}d" for item in self.initialize) for dim in (2, 3)}
        expected = {dim: count for dim, count in expected.items() if count}
        if not expected:
            return True
        deadline = time.monotonic() + self.INITIAL_STATE_TIMEOUT
        while True:
            actual = {dim: len(self.manager.status_func([], dim=dim)) for dim in expected}
            if actual == expected:
                self.vlog.info(f"SCIENCEBOARD_KALGEBRA_INIT_VALID expected={expected} actual={actual}")
                return True
            if time.monotonic() >= deadline:
                self.vlog.error(f"SCIENCEBOARD_KALGEBRA_INIT_INVALID expected={expected} actual={actual}")
                return False
            time.sleep(0.5)

    def init(self) -> bool:
        # Shared by Vanilla and Ours. A successful HTTP ACK alone does not
        # establish that Qt has populated the initial plot model.
        for attempt in range(self.INITIAL_STATE_ATTEMPTS):
            if not super().init():
                return False
            if self._initial_function_counts_valid():
                return True
            self.vlog.warning(f"SCIENCEBOARD_KALGEBRA_INIT_RETRY attempt={attempt + 1}")
        raise KAlgebraAPIError(
            "SCIENCEBOARD_KALGEBRA_INFRASTRUCTURE_ERROR: initial function count never matched task setup"
        )

    def __init__(
        self,
        config_path: str,
        manager: VMManager,
        *args,
        **kwargs
    ) -> None:
        # to enable Pylance type checker
        assert isinstance(manager, VMManager)
        self.manager = manager

        super().__init__(config_path, manager, *args, **kwargs)
        self.check_config()

    @Task._stop_handler
    def eval(self) -> bool:
        # MRO: VMTask -> VTask -> Task -> TaskMixin -> object
        return super(Task, self).eval()
