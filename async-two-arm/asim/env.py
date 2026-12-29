"""ALOHA bimanual transfer-cube task with end-effector control, simulation only.

Action (16): left [xyz(3), quat(4), gripper(1)], right [same]. Gripper 1 = open, 0 = closed.
Reward 4 = the cube was handed from the right arm to the left arm and lifted.
"""
import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from gym_aloha.constants import DT, ASSETS_DIR
from gym_aloha.tasks.sim_end_effector import TransferCubeEndEffectorTask

SUBSTEP_HZ = round(1 / DT)   # 50 Hz control


class StateOnlyTransferCube(TransferCubeEndEffectorTask):
    """Same task, but skips camera rendering so it runs headless and fast."""
    def get_observation(self, physics):
        import collections
        obs = collections.OrderedDict()
        obs["qpos"] = self.get_qpos(physics)
        obs["qvel"] = self.get_qvel(physics)
        obs["env_state"] = self.get_env_state(physics)
        return obs


def make_env():
    physics = mujoco.Physics.from_xml_path(str(ASSETS_DIR / "bimanual_viperx_end_effector_transfer_cube.xml"))
    return control.Environment(physics, StateOnlyTransferCube(), float("inf"),
                               control_timestep=DT, n_sub_steps=None, flat_observation=False)


def reset(env, seed):
    """Seeded reset. The task draws the cube pose itself, so patch its sampler."""
    import gym_aloha.tasks.sim_end_effector as ee
    from gym_aloha.utils import sample_box_pose
    ee.sample_box_pose = lambda seed_=None: sample_box_pose(seed)
    return env.reset()


def state_vector(ts, physics):
    """Low-dimensional observation: joint positions (14) plus cube position (3)."""
    qpos = ts.observation["qpos"]
    box = physics.named.data.qpos["red_box_joint"][:3]
    return np.concatenate([qpos, box]).astype(np.float32)


def mocap(physics):
    return np.concatenate([physics.data.mocap_pos[0], physics.data.mocap_quat[0]]), \
           np.concatenate([physics.data.mocap_pos[1], physics.data.mocap_quat[1]])
