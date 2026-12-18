"""Ручное телеуправление Franka Panda с записью эпизодов.

Запуск:
    # Запись в NPZ
    python3 teleop.py --save_dir dataset/manual
    # Запись в LeRobotDataset
    python3 teleop.py --save_dir dataset/manual_lerobot --format lerobot
    python3 teleop.py --demo
"""
import argparse
import os
import signal
import sys
import time
from collections import deque

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from env import PandaPickCubeEnv, NUM_ARM_JOINTS
from expert_scripted import ScriptedExpert

signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def parse_args():
    parser = argparse.ArgumentParser(description="Телеуправление PandaPickCube")
    parser.add_argument(
        "--save_dir", type=str, default="dataset/manual",
        help="Папка для сохранения эпизодов",
    )
    parser.add_argument(
        "--format", choices=["npz", "lerobot"], default="npz",
        help="Формат сохраняемого датасета",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Демо-режим: случайные действия, без сохранения",
    )
    return parser.parse_args()


class TeleopController:
    """Преобразование нажатий клавиш в шаги гриппера по XYZ."""

    DIRECTIONS = {
        glfw.KEY_UP: (1, 0, 0),
        glfw.KEY_DOWN: (-1, 0, 0),
        glfw.KEY_LEFT: (0, 1, 0),
        glfw.KEY_RIGHT: (0, -1, 0),
        glfw.KEY_PAGE_UP: (0, 0, 1),
        glfw.KEY_PAGE_DOWN: (0, 0, -1),
    }
    STEP_METERS = 0.01
    MAX_OFFSET_METERS = 0.04

    def __init__(self, env):
        self._ik = ScriptedExpert(env)
        self._keys = deque()
        self.reset()

    def reset(self):
        self._keys.clear()
        self._ik.reset()
        self._target = self._ik._grasp_point()
        self.gripper_open = True
        self.save_requested = False
        self.cancel_requested = False

    def key_callback(self, key):
        self._keys.append(key)

    def next_action(self):
        while self._keys:
            key = self._keys.popleft()
            direction = self.DIRECTIONS.get(key)
            if direction is not None:
                point = self._ik._grasp_point()
                offset = self._target - point + self.STEP_METERS * np.array(direction)
                self._target = point + np.clip(offset, -self.MAX_OFFSET_METERS, self.MAX_OFFSET_METERS)
            elif key == glfw.KEY_SPACE:
                self.gripper_open = not self.gripper_open
            elif key == glfw.KEY_ENTER:
                self.save_requested = True
            elif key == glfw.KEY_ESCAPE:
                self.cancel_requested = True

        action = np.empty(NUM_ARM_JOINTS + 1, dtype=np.float32)
        action[:NUM_ARM_JOINTS] = self._ik._ik_delta(self._target)
        action[NUM_ARM_JOINTS] = 1.0 if self.gripper_open else -1.0
        return action


def save_npz_episode(save_dir, obs_list, action_list, success):
    """Сохранить ручной эпизод в исходном учебном формате NPZ."""
    os.makedirs(save_dir, exist_ok=True)
    index = len([name for name in os.listdir(save_dir) if name.endswith(".npz")])
    filename = os.path.join(save_dir, f"episode_{index:04d}.npz")

    obs_arr = np.stack(obs_list).astype(np.uint8)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(len(act_arr), dtype=np.float32)
    dones[-1] = 1.0
    np.savez(
        filename,
        obs=obs_arr,
        actions=act_arr,
        dones=dones,
        success=int(success),
    )
    print(f"Эпизод сохранён: {filename} ({len(act_arr)} шагов)")


def save_lerobot_episode(writer, obs_list, state_list, action_list):
    obs_arr = np.stack(obs_list).astype(np.uint8)
    state_arr = np.stack(state_list).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    writer.add_episode(obs_arr, state_arr, act_arr)
    print(f"Эпизод сохранён в LeRobotDataset ({len(action_list)} шагов)")


def run_demo(env):
    """Демо-режим: случайные действия в MuJoCo viewer."""
    print("Демо-режим: робот выполняет случайные движения.")
    print("Закройте окно для выхода.")

    mj_data = mujoco.MjData(env.model)
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)

    with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
        env.reset(seed=42)
        mj_data.qpos[:] = env.data.qpos[:]
        mj_data.qvel[:] = env.data.qvel[:]

        while viewer.is_running():
            action = np.random.uniform(-0.3, 0.3, size=8).astype(np.float32)
            action[7] = 1.0

            _, _, done = env.step(action)

            mj_data.qpos[:] = env.data.qpos[:]
            mj_data.qvel[:] = env.data.qvel[:]
            mujoco.mj_forward(env.model, mj_data)
            viewer.sync()
            time.sleep(0.05)

            if done:
                env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]


def run_teleop(env, save_dir, output_format):
    """Интерактивный режим: управление с клавиатуры."""
    controller = TeleopController(env)
    writer = None
    if output_format == "lerobot":
        # LeRobot не требуется для записи в NPZ.
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)

    print("Телеуправление Franka Panda")
    print("  Стрелки ← → ↑ ↓   — перемещение в плоскости")
    print("  PageUp / PageDown   — вверх/вниз")
    print("  Пробел              — открыть/закрыть гриппер")
    print("  Enter               — сохранить эпизод при успехе")
    print("  Esc                 — отменить текущую попытку")
    print(f"  Формат записи        — {output_format}")
    print()

    mj_data = mujoco.MjData(env.model)

    try:
        viewer_context = mujoco.viewer.launch_passive(
            env.model, mj_data, key_callback=controller.key_callback
        )
        with viewer_context as viewer:
            while viewer.is_running():
                obs = env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]
                mujoco.mj_forward(env.model, mj_data)
                viewer.sync()

                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                action_list = []
                controller.reset()

                print("Новый эпизод. Управляйте роботом...")

                while viewer.is_running():
                    action = controller.next_action()
                    if controller.cancel_requested:
                        print("Попытка отменена.")
                        break

                    action_list.append(action)

                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())

                    mj_data.qpos[:] = env.data.qpos[:]
                    mj_data.qvel[:] = env.data.qvel[:]
                    mujoco.mj_forward(env.model, mj_data)
                    viewer.sync()
                    time.sleep(0.05)

                    if controller.save_requested and not success:
                        print("Эпизод пока не сохранён: доставьте куб к цели.")
                        controller.save_requested = False

                    if done:
                        if success:
                            if writer is None:
                                save_npz_episode(
                                    save_dir, obs_list[:-1], action_list, success=True
                                )
                            else:
                                save_lerobot_episode(
                                    writer, obs_list[:-1], state_list[:-1], action_list
                                )
                        else:
                            print("Таймаут. Попробуйте снова.")
                        break
    finally:
        if writer is not None:
            writer.finalize()


def main():
    args = parse_args()
    env = PandaPickCubeEnv()
    env.reset(seed=0)

    try:
        if args.demo:
            run_demo(env)
        else:
            run_teleop(env, args.save_dir, args.format)
    finally:
        env.close()


if __name__ == "__main__":
    main()
