"""The wide ("v2") toy blocks collection task and the env-based success judgment of the state machine.

Nothing here starts Isaac Sim or needs isaaclab. The pure settings (``wide_ranges.py``) are loaded by path;
the real cfg files are read as source text, so a drifting copy of an evaluation or collection number fails
the test. The state machine and the wide cfg are loaded against small stand-ins for isaaclab / leisaac.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "packages/simulator/src/simulator/tasks/toy_blocks_collection"
CFG_FILE = TASKS / "toy_blocks_collection_env_cfg.py"
WIDE_CFG_FILE = TASKS / "toy_blocks_collection_wide_env_cfg.py"
WIDE_RANGES_FILE = TASKS / "wide_ranges.py"
INIT_FILE = TASKS / "__init__.py"
EVAL_FILE = ROOT / "eval/toy_blocks_collection_eval.py"
SM_FILE = ROOT / "packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py"
GENERATE_FILE = ROOT / "scripts/datagen/generate.py"
ANALYZE_FILE = ROOT / "scripts/datagen/analyze_probe_log.py"
BLOCKS = ("green_block", "blue_block", "red_block")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wide = _load("wide_ranges_under_test", WIDE_RANGES_FILE)


# --- reading the real cfg files -----------------------------------------------------------------------------


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _nominal_xy(path: Path) -> dict[str, tuple[float, float]]:
    """init_state.pos (x, y) of each block in the scene cfg class body."""
    out = {}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) in BLOCKS:
            init = {k.arg: k.value for k in node.value.keywords}["init_state"]
            pos = ast.literal_eval({k.arg: k.value for k in init.keywords}["pos"])
            out[node.target.id] = (pos[0], pos[1])
    return out


def _pose_ranges(path: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """The literal ``pose_ranges`` dict given to randomize_objects_apart."""
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "randomize_objects_apart":
            kwargs = {k.arg: k.value for k in node.keywords}
            return ast.literal_eval(kwargs["pose_ranges"])
    raise AssertionError(f"no randomize_objects_apart in {path}")


def _call_kwargs(path: Path, func_name: str) -> dict:
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == func_name:
            return {k.arg: ast.literal_eval(k.value) for k in node.keywords if isinstance(k.value, (ast.Constant, ast.Tuple, ast.Dict))}
    raise AssertionError(f"no {func_name} in {path}")


def _absolute_box(path: Path, name: str) -> dict[str, tuple[float, float]]:
    nominal = _nominal_xy(path)[name]
    ranges = _pose_ranges(path)[name]
    return {
        "x": (nominal[0] + ranges["x"][0], nominal[0] + ranges["x"][1]),
        "y": (nominal[1] + ranges["y"][0], nominal[1] + ranges["y"][1]),
    }


EPS = 1e-9


def _contains(outer: dict, inner: dict) -> bool:
    return all(outer[a][0] <= inner[a][0] + EPS and outer[a][1] >= inner[a][1] - EPS for a in ("x", "y"))


# --- the numbers copied into wide_ranges.py stay equal to the cfg files --------------------------------------


def test_copied_nominals_and_half_widths_match_the_cfg_files() -> None:
    assert _nominal_xy(CFG_FILE) == wide.COLLECTION_NOMINAL_XY
    assert _nominal_xy(EVAL_FILE) == wide.EVAL_NOMINAL_XY
    for name in BLOCKS:
        for path, half in ((CFG_FILE, wide.COLLECTION_HALF_WIDTH), (EVAL_FILE, wide.EVAL_HALF_WIDTH)):
            ranges = _pose_ranges(path)[name]
            assert ranges["x"] == (-half, half) and ranges["y"] == (-half, half)
    assert _call_kwargs(CFG_FILE, "randomize_objects_apart")["min_distance"] == wide.MIN_DISTANCE
    assert _call_kwargs(EVAL_FILE, "randomize_objects_apart")["min_distance"] == wide.MIN_DISTANCE


def test_eval_and_collection_boxes_computed_here_agree_with_the_module() -> None:
    for name in BLOCKS:
        for path, box in ((CFG_FILE, wide.collection_box(name)), (EVAL_FILE, wide.eval_box(name))):
            expected = _absolute_box(path, name)
            for axis in ("x", "y"):
                assert box[axis] == pytest.approx(expected[axis])


# --- position ranges -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", BLOCKS)
def test_wide_box_contains_the_eval_box_and_the_default_collection_box(name: str) -> None:
    box = wide.resolve_wide_boxes({})[name]
    assert _contains(box, _absolute_box(EVAL_FILE, name))
    assert _contains(box, _absolute_box(CFG_FILE, name))


@pytest.mark.parametrize("name", BLOCKS)
def test_wide_box_extends_beyond_both_by_the_margin(name: str) -> None:
    """Each side is exactly 2 cm beyond the union of the two boxes."""
    box = wide.resolve_wide_boxes({})[name]
    a, b = _absolute_box(EVAL_FILE, name), _absolute_box(CFG_FILE, name)
    for axis in ("x", "y"):
        assert box[axis][0] == pytest.approx(min(a[axis][0], b[axis][0]) - 0.02)
        assert box[axis][1] == pytest.approx(max(a[axis][1], b[axis][1]) + 0.02)


def test_default_boxes_numbers() -> None:
    boxes = wide.resolve_wide_boxes({})
    assert boxes["green_block"]["x"] == pytest.approx((3.18, 3.50))
    assert boxes["green_block"]["y"] == pytest.approx((0.77, 1.02))
    assert boxes["blue_block"]["x"] == pytest.approx((3.28, 3.47))
    assert boxes["blue_block"]["y"] == pytest.approx((0.73, 0.87))
    assert boxes["red_block"]["x"] == pytest.approx((3.34, 3.57))
    assert boxes["red_block"]["y"] == pytest.approx((0.67, 0.97))


def test_pose_ranges_are_offsets_from_the_cfg_init_state() -> None:
    boxes = wide.resolve_wide_boxes({})
    ranges = wide.pose_ranges_from_boxes(boxes, _nominal_xy(CFG_FILE))
    for name in BLOCKS:
        nominal = _nominal_xy(CFG_FILE)[name]
        for i, axis in enumerate(("x", "y")):
            assert nominal[i] + ranges[name][axis][0] == pytest.approx(boxes[name][axis][0])
            assert nominal[i] + ranges[name][axis][1] == pytest.approx(boxes[name][axis][1])
        assert ranges[name]["z"] == (0.0, 0.0)


def test_margin_env_var_widens_every_box() -> None:
    base, wider = wide.resolve_wide_boxes({}), wide.resolve_wide_boxes({"TOYBLOCKS_WIDE_MARGIN": "0.05"})
    for name in BLOCKS:
        for axis in ("x", "y"):
            assert wider[name][axis][0] == pytest.approx(base[name][axis][0] - 0.03)
            assert wider[name][axis][1] == pytest.approx(base[name][axis][1] + 0.03)


def test_ranges_env_var_overrides_only_what_it_names() -> None:
    text = json.dumps({"green_block": {"x": [3.2, 3.4]}, "red_block": {"x": [3.4, 3.5], "y": [0.7, 0.8]}})
    boxes = wide.resolve_wide_boxes({"TOYBLOCKS_WIDE_RANGES": text})
    default = wide.resolve_wide_boxes({})
    assert boxes["green_block"]["x"] == (3.2, 3.4) and boxes["green_block"]["y"] == default["green_block"]["y"]
    assert boxes["red_block"] == {"x": (3.4, 3.5), "y": (0.7, 0.8)}
    assert boxes["blue_block"] == default["blue_block"]


@pytest.mark.parametrize(
    "bad",
    ["not json", "[1, 2]", '{"purple_block": {"x": [0, 1]}}', '{"green_block": {"z": [0, 1]}}',
     '{"green_block": {"x": [1, 0]}}', '{"green_block": {"x": [1]}}'],
)
def test_bad_ranges_env_var_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        wide.resolve_wide_boxes({"TOYBLOCKS_WIDE_RANGES": bad})


def test_negative_margin_is_rejected() -> None:
    with pytest.raises(ValueError):
        wide.resolve_wide_boxes({"TOYBLOCKS_WIDE_MARGIN": "-0.01"})


# --- lighting and wording ------------------------------------------------------------------------------------


def test_light_ranges_cover_the_eval_ranges() -> None:
    eval_light = _call_kwargs(EVAL_FILE, "randomize_light_conditions")
    lo, hi = wide.LIGHT_INTENSITY_RANGE
    assert lo <= eval_light["intensity_range"][0] and hi >= eval_light["intensity_range"][1]
    assert lo <= 2500.0 and hi >= 8000.0
    tlo, thi = wide.LIGHT_COLOR_TEMPERATURE_RANGE
    assert tlo <= eval_light["color_temperature_range"][0] and thi >= eval_light["color_temperature_range"][1]
    assert tlo <= 3000.0 and thi >= 6500.0


def test_reference_weights_are_half_and_half_like_the_eval() -> None:
    assert wide.REFERENCE_WEIGHTS == {"name": 0.5, "color": 0.5}
    eval_weights = None
    for node in ast.walk(_tree(EVAL_FILE)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "reference_weights":
            eval_weights = ast.literal_eval(node.value)
    assert eval_weights == wide.REFERENCE_WEIGHTS


# --- the wide cfg, run against stand-ins ---------------------------------------------------------------------


def _install_cfg_stubs(monkeypatch):
    """Stand-ins so toy_blocks_collection_wide_env_cfg.py runs without isaaclab; returns the recorded options."""
    calls: dict = {}

    def stub(name: str, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def randomize_objects_apart(pose_ranges, min_distance, max_retries=5):
        return ("apart", pose_ranges, min_distance, max_retries)

    def randomize_light_conditions(name, intensity_range, color_variation, textures, color_temperature_range=None):
        return ("light", name, intensity_range, color_temperature_range)

    def choose_object_reference_forms(weights):
        return ("forms", dict(weights))

    def domain_randomization(env_cfg, random_options):
        for idx, item in enumerate(random_options):
            setattr(env_cfg.events, f"domain_randomize_{idx}", item)

    stub("isaaclab")
    stub("isaaclab.utils", configclass=lambda cls: cls)
    stub("leisaac")
    stub("leisaac.utils")
    stub("leisaac.utils.domain_randomization", domain_randomization=domain_randomization)
    stub("simulator")
    stub("simulator.utils")
    stub(
        "simulator.utils.domain_randomization",
        randomize_objects_apart=randomize_objects_apart,
        randomize_light_conditions=randomize_light_conditions,
        choose_object_reference_forms=choose_object_reference_forms,
    )

    nominal = _nominal_xy(CFG_FILE)

    class Obj:
        def __init__(self, xy):
            self.init_state = types.SimpleNamespace(pos=(xy[0], xy[1], 0.45))

    class Parent:
        """What the real parent does in __post_init__: register the narrow randomization as events 0..2."""

        reference_weights = {"name": 0.99, "color": 0.01}

        def __init__(self):
            self.scene = types.SimpleNamespace(**{n: Obj(xy) for n, xy in nominal.items()})
            self.events = types.SimpleNamespace()
            self.__post_init__()

        def __post_init__(self):
            domain_randomization(self, ["narrow-positions", "narrow-light", ("forms", self.reference_weights)])

    package = types.ModuleType("simulator.tasks.toy_blocks_collection")
    package.__path__ = [str(TASKS)]
    monkeypatch.setitem(sys.modules, "simulator.tasks", types.ModuleType("simulator.tasks"))
    monkeypatch.setitem(sys.modules, "simulator.tasks.toy_blocks_collection", package)
    stub("simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg", ToyBlocksCollectionEnvCfg=Parent)
    monkeypatch.setitem(sys.modules, "simulator.tasks.toy_blocks_collection.wide_ranges", wide)
    package.wide_ranges = wide

    spec = importlib.util.spec_from_file_location(
        "simulator.tasks.toy_blocks_collection.toy_blocks_collection_wide_env_cfg", WIDE_CFG_FILE
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, calls


def test_wide_cfg_replaces_the_three_parent_events(monkeypatch) -> None:
    module, _ = _install_cfg_stubs(monkeypatch)
    monkeypatch.delenv("TOYBLOCKS_WIDE_MARGIN", raising=False)
    monkeypatch.delenv("TOYBLOCKS_WIDE_RANGES", raising=False)
    cfg = module.ToyBlocksCollectionWideEnvCfg()
    assert not hasattr(cfg.events, "domain_randomize_3")

    kind, pose_ranges, min_distance, max_retries = cfg.events.domain_randomize_0
    assert kind == "apart" and min_distance == 0.08 and max_retries >= 5
    nominal = _nominal_xy(CFG_FILE)
    for name in BLOCKS:
        absolute = {
            axis: (nominal[name][i] + pose_ranges[name][axis][0], nominal[name][i] + pose_ranges[name][axis][1])
            for i, axis in enumerate(("x", "y"))
        }
        assert _contains(absolute, _absolute_box(EVAL_FILE, name)), name
        assert _contains(absolute, _absolute_box(CFG_FILE, name)), name

    kind, light_name, intensity, temperature = cfg.events.domain_randomize_1
    assert (kind, light_name) == ("light", "rect_light")
    assert intensity[0] <= 2500 and intensity[1] >= 8000 and temperature[0] <= 3000 and temperature[1] >= 6500

    assert cfg.events.domain_randomize_2 == ("forms", {"name": 0.5, "color": 0.5})


def test_wide_cfg_follows_the_environment_overrides(monkeypatch) -> None:
    module, _ = _install_cfg_stubs(monkeypatch)
    monkeypatch.setenv("TOYBLOCKS_WIDE_RANGES", json.dumps({"green_block": {"x": [3.0, 3.1], "y": [0.5, 0.6]}}))
    cfg = module.ToyBlocksCollectionWideEnvCfg()
    pose_ranges = cfg.events.domain_randomize_0[1]
    nominal = _nominal_xy(CFG_FILE)["green_block"]
    assert pose_ranges["green_block"]["x"] == pytest.approx((3.0 - nominal[0], 3.1 - nominal[0]))
    assert pose_ranges["green_block"]["y"] == pytest.approx((0.5 - nominal[1], 0.6 - nominal[1]))


def test_wide_cfg_fails_loudly_if_the_parent_event_layout_changes(monkeypatch) -> None:
    module, _ = _install_cfg_stubs(monkeypatch)
    parent = sys.modules["simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg"].ToyBlocksCollectionEnvCfg

    def extra_event(self):
        for i in range(4):
            setattr(self.events, f"domain_randomize_{i}", i)

    monkeypatch.setattr(parent, "__post_init__", extra_event)
    with pytest.raises(AssertionError):
        module.ToyBlocksCollectionWideEnvCfg()


def test_wide_task_is_registered_without_touching_the_default_id() -> None:
    text = INIT_FILE.read_text()
    assert 'id="HCIS-ToyBlocksCollection-SingleArm-v0"' in text
    assert 'id="HCIS-ToyBlocksCollection-SingleArm-Wide-v0"' in text
    assert "toy_blocks_collection_wide_env_cfg:ToyBlocksCollectionWideEnvCfg" in text
    assert "HCIS-ToyBlocksCollection-SingleArm-Wide-v0" in GENERATE_FILE.read_text()


def test_default_cfg_values_and_eval_file_are_unchanged() -> None:
    """The default collection numbers the notes document (v1 data came from them)."""
    cfg = _pose_ranges(CFG_FILE)
    assert all(cfg[n]["x"] == (-0.05, 0.05) and cfg[n]["y"] == (-0.05, 0.05) for n in BLOCKS)
    light = _call_kwargs(CFG_FILE, "randomize_light_conditions")
    assert light["intensity_range"] == (4500.0, 5500.0) and light["color_temperature_range"] == (5300.0, 5900.0)
    for node in ast.walk(_tree(CFG_FILE)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "reference_weights":
            assert ast.literal_eval(node.value) == {"name": 0.99, "color": 0.01}


# --- state machine success judgment --------------------------------------------------------------------------


def _quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by the inverse of the (w, x, y, z) quaternion ``quat`` (isaaclab.utils.math semantics)."""
    w, xyz = quat[..., :1], quat[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec - w * t + torch.cross(xyz, t, dim=-1)


def _real_toys_in_box():
    """The ``toys_in_box`` function of the real cfg file, compiled with a real quat_apply_inverse."""
    source = CFG_FILE.read_text()
    func = next(n for n in _tree(CFG_FILE).body if isinstance(n, ast.FunctionDef) and n.name == "toys_in_box")
    namespace = {
        "torch": torch,
        "quat_apply_inverse": _quat_apply_inverse,
        "SceneEntityCfg": object,
        "RigidObject": object,
    }
    code = ast.Module(body=[func], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(CFG_FILE), "exec"), namespace)  # noqa: S102
    assert source  # the real file was read
    return namespace["toys_in_box"]


def _real_success_params() -> dict:
    """``params`` of the success DoneTerm as written in the cfg file (entity cfgs become objects with ``.name``)."""
    for node in ast.walk(_tree(CFG_FILE)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "DoneTerm":
            params_node = {k.arg: k.value for k in node.keywords}["params"]
            expression = ast.fix_missing_locations(ast.Expression(params_node))
            namespace = {"SceneEntityCfg": lambda name: types.SimpleNamespace(name=name)}
            return eval(compile(expression, str(CFG_FILE), "eval"), namespace)  # noqa: S307
    raise AssertionError("no DoneTerm")


@pytest.fixture
def sm_module(monkeypatch):
    def stub(name: str, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    fake = lambda *a, **k: (_ for _ in ()).throw(NotImplementedError)  # noqa: E731
    stub("isaaclab")
    stub("isaaclab.utils")
    stub(
        "isaaclab.utils.math",
        axis_angle_from_quat=fake, matrix_from_quat=fake, quat_apply=fake,
        quat_from_euler_xyz=fake, quat_inv=fake, quat_mul=fake,
    )
    stub("leisaac")
    stub("leisaac.datagen")
    stub("leisaac.datagen.state_machine")
    stub("leisaac.datagen.state_machine.base", StateMachineBase=object)
    return _load("toy_blocks_sm_under_test", SM_FILE)


class FakeAsset:
    def __init__(self, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        self.data = types.SimpleNamespace(
            root_pos_w=torch.tensor([pos], dtype=torch.float32), root_quat_w=torch.tensor([quat], dtype=torch.float32)
        )


class _Scene:
    def __init__(self, env_origins, assets):
        self.env_origins = env_origins
        self._assets = assets

    def __getitem__(self, name):
        return self._assets[name]


class FakeEnv:
    """One env, shifted by a non-zero env origin; the box is yawed +90 degrees like the real one."""

    num_envs = 1
    device = "cpu"

    def __init__(self, box_pos, block_offsets_world):
        box = (box_pos[0] + 100.0, box_pos[1], box_pos[2])
        assets = {"storage_box": FakeAsset(box, (0.7071068, 0.0, 0.0, 0.7071068))}
        for name, d in zip(BLOCKS, block_offsets_world):
            assets[name] = FakeAsset((box[0] + d[0], box[1] + d[1], box[2] + d[2]))
        self.scene = _Scene(torch.tensor([[100.0, 0.0, 0.0]]), assets)


BOX = (3.0, 0.8, 0.36348)
CENTER = (0.0, 0.0, 0.05)


def _env(*offsets):
    return FakeEnv(BOX, offsets)


def _env_success(sm_module):
    sm = sm_module.ToyBlocksCollectionStateMachine()
    sm.use_env_success(_real_toys_in_box(), _real_success_params())
    return sm


def test_option_is_off_by_default_and_success_mask_is_the_own_judgment(sm_module) -> None:
    sm = sm_module.ToyBlocksCollectionStateMachine()
    assert sm._env_success is None
    inside = _env(CENTER, CENTER, CENTER)
    assert sm.success_mask(inside).tolist() == [True]
    assert sm.success_mask(inside).tolist() == sm.own_success_mask(inside).tolist()


@pytest.mark.parametrize(
    "offsets, expected",
    [
        ((CENTER, CENTER, CENTER), True),
        ((CENTER, CENTER, (0.119, 0.0, 0.05)), True),    # inside the +-0.12 world box
        ((CENTER, CENTER, (0.121, 0.0, 0.05)), False),
        ((CENTER, CENTER, (0.0, -0.119, 0.05)), True),
        ((CENTER, CENTER, (0.0, 0.0, 0.079)), True),
        ((CENTER, CENTER, (0.0, 0.0, 0.081)), False),
        ((CENTER, CENTER, (0.0, 0.0, -0.079)), True),    # below the box bottom still counts for the own judgment
    ],
)
def test_default_judgment_is_the_world_axis_box_as_before(sm_module, offsets, expected) -> None:
    sm = sm_module.ToyBlocksCollectionStateMachine()
    assert sm.success_mask(_env(*offsets)).tolist() == [expected]


@pytest.mark.parametrize(
    "offsets, own, env",
    [
        ((CENTER, CENTER, CENTER), True, True),
        # world dx = +0.10: inside the own +-0.12 box, but box-frame y = -0.10 < -0.0959 -> env says no
        ((CENTER, CENTER, (0.10, 0.0, 0.05)), True, False),
        # world dy = -0.14: outside the own +-0.12 box, but box-frame x = -0.14 > -0.1425 -> env says yes
        ((CENTER, CENTER, (0.0, -0.14, 0.05)), False, True),
        # z 9 cm above the box bottom: own limit 8 cm says no, env limit 11 cm says yes
        ((CENTER, CENTER, (0.0, 0.0, 0.09)), False, True),
        # z below the box bottom: the own box allows it, env needs z > 0
        ((CENTER, CENTER, (0.0, 0.0, -0.02)), True, False),
        # box-frame x just outside (dy = +0.134 > 0.1332)
        ((CENTER, CENTER, (0.0, 0.134, 0.05)), False, False),
    ],
)
def test_env_option_uses_box_frame_ranges_and_differs_from_the_own_box(sm_module, offsets, own, env) -> None:
    env_sm = _env_success(sm_module)
    scene = _env(*offsets)
    assert env_sm.own_success_mask(scene).tolist() == [own]
    assert env_sm.success_mask(scene).tolist() == [env]
    # turning the option on changes nothing about the machine's own judgment
    assert sm_module.ToyBlocksCollectionStateMachine().success_mask(_env(*offsets)).tolist() == [own]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_env_option_needs_every_block_inside(sm_module, which) -> None:
    offsets = [CENTER, CENTER, CENTER]
    offsets[which] = (0.0, 0.2, 0.05)  # one block well outside the box
    assert _env_success(sm_module).success_mask(_env(*offsets)).tolist() == [False]


def test_env_option_survives_reset(sm_module) -> None:
    sm = _env_success(sm_module)
    sm.reset()
    assert sm._env_success is not None


def test_env_option_calls_the_funcs_with_the_given_params(sm_module) -> None:
    seen = {}

    def func(env, **params):
        seen["params"] = params
        return torch.tensor([True])

    sm = sm_module.ToyBlocksCollectionStateMachine()
    sm.use_env_success(func, {"x_range": (0.0, 1.0)})
    assert sm.success_mask(_env(CENTER, CENTER, CENTER)).tolist() == [True]
    assert seen["params"] == {"x_range": (0.0, 1.0)}


def test_success_term_ranges_are_the_ones_in_the_cfg_file() -> None:
    params = _real_success_params()
    assert params["x_range"] == (-0.1425, 0.1332)
    assert params["y_range"] == (-0.0959, 0.0932)
    assert params["z_range"] == (0.0, 0.11)


# --- generate.py wiring (source level: the script needs the simulator to import) -------------------------------


def test_generate_py_wiring() -> None:
    text = GENERATE_FILE.read_text()
    tree = ast.parse(text)
    flags = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant):
                flags[node.args[0].value] = {k.arg: k.value for k in node.keywords}
    assert "--success_from_env" in flags
    assert ast.literal_eval(flags["--success_from_env"]["action"]) == "store_true"  # off by default
    assert "sm.use_env_success(env_success_term.func, env_success_term.params)" in text
    assert text.index("env_success_term = getattr") < text.index("\n    _configure_env_cfg(env_cfg")
    assert '"[EpisodeInit] "' in text and "bool(success)" in text


# --- analysis of the generate log ----------------------------------------------------------------------------


analyze = _load("analyze_probe_log_under_test", ANALYZE_FILE)


def _line(episode, success, green, blue, red, sm=None, env=None, ansi=False):
    record = {"episode": episode, "env": 0, "success": success}
    if sm is not None:
        record.update(sm_success=sm, env_success=env)
    record["pos"] = {"green_block": green, "blue_block": blue, "red_block": red}
    text = "[EpisodeInit] " + json.dumps(record)
    return ("\x1b[92m" + text + "\x1b[0m") if ansi else text


def test_parse_log_skips_noise_and_ansi() -> None:
    text = "\n".join(
        [
            "Start Recording!!!",
            _line(1, True, [3.3, 0.9], [3.4, 0.8], [3.5, 0.9]),
            "[Data Usage]1/10 success.",
            _line(2, False, [3.2, 0.8], [3.3, 0.8], [3.5, 0.7], ansi=True),
            "[EpisodeInit] {broken",
        ]
    )
    records = analyze.parse_log(text)
    assert [r["episode"] for r in records] == [1, 2]
    assert records[1]["success"] is False


def test_summarize_finds_the_failing_corner() -> None:
    records = []
    for i in range(6):  # green far left fails, near right succeeds
        records.append(json.loads(_line(i, False, [3.18 + 0.001 * i, 0.9], [3.4, 0.8], [3.5, 0.9]).split("] ", 1)[1]))
    for i in range(6):
        records.append(json.loads(_line(10 + i, True, [3.48 - 0.001 * i, 0.9], [3.4, 0.8], [3.5, 0.9]).split("] ", 1)[1]))
    summary = analyze.summarize(records, bins=3)
    green = summary["objects"]["green_block"]
    assert summary["episodes"] == 12 and summary["successes"] == 6
    xs = green["marginals"]["x"]
    assert (xs[0]["ok"], xs[0]["n"]) == (0, 6) and (xs[2]["ok"], xs[2]["n"]) == (6, 6)
    assert len(green["failed_positions"]) == 6
    report = analyze.format_report(summary, min_n=2)
    assert "green_block: 6/12 ok" in report and "!" in report


def test_summarize_agreement_between_state_machine_and_env() -> None:
    records = [
        json.loads(_line(1, True, [3.3, 0.9], [3.4, 0.8], [3.5, 0.9], sm=True, env=True).split("] ", 1)[1]),
        json.loads(_line(2, False, [3.3, 0.9], [3.4, 0.8], [3.5, 0.9], sm=True, env=False).split("] ", 1)[1]),
        json.loads(_line(3, False, [3.3, 0.9], [3.4, 0.8], [3.5, 0.9], sm=False, env=False).split("] ", 1)[1]),
    ]
    agree = analyze.summarize(records, judge="success")["agreement"]
    assert agree == {"episodes": 3, "sm_only": 1, "env_only": 0, "both": 1, "neither": 1}
    assert analyze.summarize(records, judge="env_success")["successes"] == 1


def test_analysis_cli(tmp_path, capsys) -> None:
    log = tmp_path / "probe.log"
    log.write_text("\n".join(_line(i, i % 2 == 0, [3.2 + 0.02 * i, 0.9], [3.4, 0.8], [3.5, 0.9]) for i in range(8)))
    out_json = tmp_path / "s.json"
    assert analyze.main([str(log), "--bins", "2", "--json", str(out_json)]) == 0
    assert "judge=success: 4/8" in capsys.readouterr().out
    assert json.loads(out_json.read_text())["episodes"] == 8
    empty = tmp_path / "empty.log"
    empty.write_text("nothing\n")
    assert analyze.main([str(empty)]) == 1
