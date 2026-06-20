from collections import deque
import numpy as np
import torch

class PID(object):
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
        self._K_P = K_P
        self._K_I = K_I
        self._K_D = K_D

        self._window = deque([0 for _ in range(n)], maxlen=n)
        self._max = 0.0
        self._min = 0.0

    def step(self, error):
        self._window.append(error)
        self._max = max(self._max, abs(error))
        self._min = -abs(self._max)
        if len(self._window) >= 2:
            integral = np.mean(self._window)
            derivative = (self._window[-1] - self._window[-2])
        else:
            integral = 0.0
            derivative = 0.0

        return self._K_P * error + self._K_I * integral + self._K_D * derivative



class PIDController(object):

    def __init__(
        self,
        pid_config=None,
        turn_KP=0.75,
        turn_KI=0.75,
        turn_KD=0.3,
        turn_n=40,
        speed_KP=5.0,
        speed_KI=0.5,
        speed_KD=1.0,
        speed_n=40,
        max_throttle=0.75,
        brake_speed=0.4,
        brake_ratio=1.1,
        clip_delta=0.25,
        aim_dist=4.0,
        angle_thresh=0.3,
        dist_thresh=10,
    ):
        if pid_config is not None:
            pid_config = dict(pid_config)
            turn_KP = pid_config.get("turn_KP", turn_KP)
            turn_KI = pid_config.get("turn_KI", turn_KI)
            turn_KD = pid_config.get("turn_KD", turn_KD)
            turn_n = pid_config.get("turn_n", turn_n)
            speed_KP = pid_config.get("speed_KP", speed_KP)
            speed_KI = pid_config.get("speed_KI", speed_KI)
            speed_KD = pid_config.get("speed_KD", speed_KD)
            speed_n = pid_config.get("speed_n", speed_n)
            max_throttle = pid_config.get("max_throttle", max_throttle)
            brake_speed = pid_config.get("brake_speed", brake_speed)
            brake_ratio = pid_config.get("brake_ratio", brake_ratio)
            clip_delta = pid_config.get("clip_delta", clip_delta)
            aim_dist = pid_config.get("aim_dist", aim_dist)
            angle_thresh = pid_config.get("angle_thresh", angle_thresh)
            dist_thresh = pid_config.get("dist_thresh", dist_thresh)

        self.turn_controller = PID(K_P=turn_KP, K_I=turn_KI, K_D=turn_KD, n=turn_n)
        self.speed_controller = PID(K_P=speed_KP, K_I=speed_KI, K_D=speed_KD, n=speed_n)
        self.max_throttle = max_throttle
        self.brake_speed = brake_speed
        self.brake_ratio = brake_ratio
        self.clip_delta = clip_delta
        self.aim_dist = aim_dist
        self.angle_thresh = angle_thresh
        self.dist_thresh = dist_thresh
        self.desired_speed = None
        self.delta_angle = None

    def control_pid(self, waypoints: np.ndarray, speed: float, target):
        ''' Predicts vehicle control with a PID controller.
        Args:
            waypoints: planned trajectory in the ego frame, shaped [T, 2]
            speed: current speed (m/s)
            target: local command target point
        '''
        if torch.is_tensor(waypoints):
            waypoints = waypoints.detach().cpu().numpy()
        waypoints = np.asarray(waypoints)
        if waypoints.ndim == 3 and waypoints.shape[0] == 1:
            waypoints = waypoints[0]

        if torch.is_tensor(target):
            target = target.detach().cpu().numpy()
        target = np.asarray(target)

        num_pairs = len(waypoints) - 1
        best_norm = 1e5
        desired_speed = 0
        aim = waypoints[0]
        for i in range(num_pairs):
            desired_speed += np.linalg.norm(waypoints[i + 1] - waypoints[i]) * 2.0 / num_pairs

            norm = np.linalg.norm((waypoints[i + 1] + waypoints[i]) / 2.0)
            if abs(self.aim_dist - best_norm) > abs(self.aim_dist - norm):
                aim = waypoints[i]
                best_norm = norm

        aim_last = waypoints[-1] - waypoints[-2]

        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        angle_last = np.degrees(np.pi / 2 - np.arctan2(aim_last[1], aim_last[0])) / 90
        angle_target = np.degrees(np.pi / 2 - np.arctan2(target[1], target[0])) / 90

        use_target_to_aim = np.abs(angle_target) < np.abs(angle)
        use_target_to_aim = use_target_to_aim or (
            np.abs(angle_target - angle_last) > self.angle_thresh and target[1] < self.dist_thresh
        )
        if use_target_to_aim:
            angle_final = angle_target
        else:
            angle_final = angle

        steer = self.turn_controller.step(angle_final)
        steer = np.clip(steer, -1.0, 1.0)

        speed_value = float(np.asarray(speed, dtype=np.float64))
        brake = desired_speed < self.brake_speed or (speed_value / desired_speed) > self.brake_ratio
        delta = np.clip(desired_speed - speed_value, 0.0, self.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.max_throttle)
        throttle = throttle if not brake else 0.0

        self.desired_speed = desired_speed
        self.delta_angle = angle_final

        metadata = {
            'speed': speed_value,
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'wp_4': tuple(waypoints[3].astype(np.float64)),
            'wp_3': tuple(waypoints[2].astype(np.float64)),
            'wp_2': tuple(waypoints[1].astype(np.float64)),
            'wp_1': tuple(waypoints[0].astype(np.float64)),
            'aim': tuple(aim.astype(np.float64)),
            'target': tuple(target.astype(np.float64)),
            'desired_speed': float(np.asarray(desired_speed, dtype=np.float64)),
            'angle': float(np.asarray(angle, dtype=np.float64)),
            'angle_last': float(np.asarray(angle_last, dtype=np.float64)),
            'angle_target': float(np.asarray(angle_target, dtype=np.float64)),
            'angle_final': float(np.asarray(angle_final, dtype=np.float64)),
            'delta': float(np.asarray(delta, dtype=np.float64)),
        }
        return steer, throttle, brake, metadata
