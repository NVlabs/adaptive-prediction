# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import pathlib
import sys
import types
from enum import Enum

import numpy as np


def _load_scene_graph_and_types():
    try:
        from trajdata.data_structures.agent import AgentType

        from trajectron.environment import scene_graph
        from trajectron.environment.node import Node

        return scene_graph, Node, AgentType
    except ModuleNotFoundError:

        class _AgentType(Enum):
            UNKNOWN = 0
            VEHICLE = 1
            PEDESTRIAN = 2

        class _Node:
            def __init__(self, node_type, node_id, data=None):
                self.type = node_type
                self.id = node_id
                self.data = data

            def __eq__(self, other):
                return (
                    isinstance(other, _Node)
                    and self.id == other.id
                    and self.type == other.type
                )

            def __hash__(self):
                return hash((self.type, self.id))

            def __repr__(self):
                return f"{self.type}/{self.id}"

        trajdata_mod = types.ModuleType("trajdata")
        trajdata_ds_mod = types.ModuleType("trajdata.data_structures")
        trajdata_agent_mod = types.ModuleType("trajdata.data_structures.agent")
        trajdata_agent_mod.AgentType = _AgentType

        trajectron_pkg = types.ModuleType("trajectron")
        trajectron_pkg.__path__ = []
        env_pkg = types.ModuleType("trajectron.environment")
        env_pkg.__path__ = []
        node_mod = types.ModuleType("trajectron.environment.node")
        node_mod.Node = _Node

        stubs = {
            "trajdata": trajdata_mod,
            "trajdata.data_structures": trajdata_ds_mod,
            "trajdata.data_structures.agent": trajdata_agent_mod,
            "trajectron": trajectron_pkg,
            "trajectron.environment": env_pkg,
            "trajectron.environment.node": node_mod,
        }

        scene_graph_path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "src"
            / "trajectron"
            / "environment"
            / "scene_graph.py"
        )
        spec = importlib.util.spec_from_file_location(
            "trajectron.environment.scene_graph", scene_graph_path
        )
        module = importlib.util.module_from_spec(spec)
        saved = {name: sys.modules.get(name) for name in stubs}
        saved_sg = sys.modules.get("trajectron.environment.scene_graph")
        try:
            sys.modules.update(stubs)
            sys.modules["trajectron.environment.scene_graph"] = module
            spec.loader.exec_module(module)
        finally:
            for name, orig in saved.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig
            if saved_sg is None:
                sys.modules.pop("trajectron.environment.scene_graph", None)
            else:
                sys.modules["trajectron.environment.scene_graph"] = saved_sg

        return module, _Node, _AgentType


def test_temporal_scene_graph_creation_without_deprecated_np_float():
    scene_graph, Node, AgentType = _load_scene_graph_and_types()

    attention_radius = {
        (AgentType.PEDESTRIAN, AgentType.PEDESTRIAN): 5.0,
        (AgentType.PEDESTRIAN, AgentType.VEHICLE): 20.0,
        (AgentType.VEHICLE, AgentType.PEDESTRIAN): 20.0,
        (AgentType.VEHICLE, AgentType.VEHICLE): 20.0,
    }

    node1 = Node(AgentType.PEDESTRIAN, "1", None)
    node2 = Node(AgentType.PEDESTRIAN, "2", None)
    scene_temp_dict = {
        node1: np.array([[0.0, 0.0], [1.0, 0.0]]),
        node2: np.array([[3.0, 0.0], [10.0, 0.0]]),
    }

    tsg = scene_graph.TemporalSceneGraph.create_from_temp_scene_dict(
        scene_temp_dict,
        attention_radius=attention_radius,
        duration=2,
    )

    assert tsg.adj_cube.shape == (2, 2, 2)
    assert tsg.adj_cube[0, 0, 1] == AgentType.PEDESTRIAN.value
    assert tsg.adj_cube[1, 0, 1] == 0
    assert tsg.weight_cube.dtype == np.float64
    assert np.isclose(tsg.weight_cube[0, 0, 1], 1.0 / 3.0)
