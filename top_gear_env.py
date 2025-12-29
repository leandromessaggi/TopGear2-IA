import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mss
import cv2
import json
import time
import pygetwindow as gw
from collections import deque
from pynput.keyboard import Controller

class TopGearEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config_path="config.json"):
        super().__init__()
        with open(config_path, "r") as f:
            cfg = json.load(f)

        self.keys = cfg["keys"]
        self.frame_w = cfg["frame_size"]["width"]
        self.frame_h = cfg["frame_size"]["height"]
        self.stack_n = cfg["stack_frames"]
        self.action_repeat = cfg["action_repeat"]
        self.reward_scale = cfg["optical_flow_reward_scale"]
        self.brake_penalty = cfg["brake_penalty"]
        self.idle_penalty = cfg["idle_penalty"]
        self.bbox = cfg["capture_bbox"]

        # Observação: pilha de frames em escala de cinza
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.stack_n, self.frame_h, self.frame_w), dtype=np.uint8
        )

        # Ações discretas
        # 0: LEFT, 1: RIGHT, 2: ACCEL, 3: BRAKE, 4: BOOST, 5: START, 6: NOOP
        self.action_space = spaces.Discrete(7)

        self.sct = mss.mss()
        self.frames = deque(maxlen=self.stack_n)
        self.prev_gray = None
        self.step_count = 0

        # Controlador de teclado do pynput
        self.kb = Controller()

    def _grab(self):
        if "left" in self.bbox:
            monitor = {
                "left": self.bbox["left"],
                "top": self.bbox["top"],
                "width": self.bbox["width"],
                "height": self.bbox["height"]
            }
            shot = self.sct.grab(monitor)
        else:
            shot = self.sct.grab(self.sct.monitors[self.bbox["monitor"]])
        img = np.array(shot)[:, :, :3]
        img = cv2.resize(img, (self.frame_w, self.frame_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray

    def _stack(self, frame):
        if len(self.frames) == 0:
            for _ in range(self.stack_n):
                self.frames.append(frame)
        else:
            self.frames.append(frame)
        return np.stack(self.frames, axis=0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Ativar a janela do RetroArch automaticamente
        try:
            win = gw.getWindowsWithTitle("RetroArch")[0]
            win.activate()
        except Exception as e:
            print("Não consegui ativar a janela do RetroArch:", e)

        print("Clique na janela do RetroArch em 3s...")
        #time.sleep(3)

        #self._press_key(self.keys["START"])
        #time.sleep(2)
        #self._press_key(self.keys["START"])
        #time.sleep(3)
        #self._press_key(self.keys["START"])
        #time.sleep(0.2)

        gray = self._grab()
        self.frames.clear()
        obs = self._stack(gray)
        self.prev_gray = gray
        self.step_count = 0
        info = {}
        return obs, info

    def step(self, action):
        for _ in range(self.action_repeat):
            self._send_action(action)
            time.sleep(0.01)

        gray = self._grab()
        obs = self._stack(gray)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        movement = float(np.mean(mag))

        reward = self.reward_scale * movement

        if action == 3:  # BRAKE
            reward += self.brake_penalty
        if movement < 0.2:
            reward += self.idle_penalty

        self.prev_gray = gray
        self.step_count += 1

        if movement < 0.1 and self.step_count > 500:
            print("Corrida terminou, reiniciando...")
            time.sleep(5)
            self._press_key(self.keys["RESET"])
            obs, info = self.reset()
            return obs, 0.0, True, False, info

        terminated = False
        truncated = False
        info = {"movement": movement}
        return obs, reward, terminated, truncated, info

    def _press_key(self, key):
        from pynput.keyboard import Key

        special_map = {
            "enter": Key.enter,
            "space": Key.space,
            "shift": Key.shift,
            "ctrl": Key.ctrl,
            "alt": Key.alt,
            "f4": Key.f4,
            "up": Key.up,
            "down": Key.down,
            "left": Key.left,
            "right": Key.right,
        }

        resolved = special_map.get(key, key)  # se estiver no mapa, usa Key; senão usa a letra normal
        self.kb.press(resolved)
        time.sleep(0.05)
        self.kb.release(resolved)

    def _send_action(self, action):
        if action == 0:
            self._press_key(self.keys["LEFT"])
        elif action == 1:
            self._press_key(self.keys["RIGHT"])
        elif action == 2:
            self.kb.press(self.keys["ACCEL"])
            time.sleep(0.05)
            self.kb.release(self.keys["ACCEL"])
        elif action == 3:
            self._press_key(self.keys["BRAKE"])
        elif action == 4:
            self._press_key(self.keys["BOOST"])
        elif action == 5:
       #     self._press_key(self.keys["START"])
       # elif action == 6:
            pass  # NOOP

    def render(self):
        pass

    def close(self):
        pass