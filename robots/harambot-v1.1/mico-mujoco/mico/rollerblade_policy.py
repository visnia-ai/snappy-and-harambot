"""Automatic steering/one-leg policy routing for Harambot v1.1's skates."""
from pathlib import Path
import json
import numpy as np
from mico.skills import load_policy

NORMAL_RUN = 'rollerblade_normal_20261111_2166924e'
ARC_RUN = 'rollerblade_arc_20261120_54a0c8ba'
FAST_RUN = 'rollerblade_fast_20261120_54a0c8ba'
BRAKE_RUN = 'rollerblade_brake_20261111_2166924e'
FAST_SPEED = .35
FAST_TURN_SPEED = .30


def approved_fast_speed(runs_dir, fast_run=FAST_RUN):
    directory = Path(runs_dir) / fast_run
    try:
        review = json.loads((directory/'approval.json').read_text())
        speed = float(review['max_forward_speed'])
        if review.get('passed') is True and .18 < speed <= FAST_SPEED and all((directory/f).is_file() for f in ('model.zip','vecnormalize.pkl')):
            return speed
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return .18


class RollerbladeController:
    def __init__(self, normal, arc, fast=None, brake=None):
        self.normal, self.arc, self.fast, self.brake = normal, arc, fast, brake
        self.label = f'{getattr(normal,"label","steering")} + {getattr(arc,"label","one-leg arcs")}'
        if fast is not None:
            self.label += f' + {getattr(fast,"label","fast skating")}'
        if brake is not None:
            self.label += f' + {getattr(brake,"label","braking")}'
        self._env = None
        self._last_time = -1.
        self._moving = False
        self._started_at = 0.
        self._stop_until = -1.
        self._braking_to_rest = False
        self._single_stage = None
        self._single_since = -1.
        self._single_ready_since = -1.
        self._last_brake_action = None
        self._previous_requested_speed = 0.
        self.declined = []  # simulation times at which a request was refused on a low battery (mico/supply.py)

    def act(self, obs, env):
        now = env.data.time
        if env is not self._env or now < self._last_time:
            self._env, self._moving = env, False
            self._stop_until = -1.
            self._braking_to_rest = False
            self._single_stage = None
            self._single_since = -1.
            self._single_ready_since = -1.
            self._last_brake_action = None
            self._previous_requested_speed = 0.
            self.declined = []
        self._last_time = now
        requested = np.asarray(env.fixed_command if env.fixed_command is not None else env.command).copy()
        supply = getattr(env, "supply", None)
        if supply is not None and supply.low_battery and (requested[0] >= .01 or abs(requested[1]) > .5):
            # Too little left to skate on: brake and stand, as the body controller declines a move.
            if not self.declined or now - self.declined[-1] > 2.:
                self.declined.append(float(now))
            requested[:] = 0.
        was_fast = self._previous_requested_speed > .2
        self._previous_requested_speed = requested[0]
        moving = requested[0] >= .01
        if moving and not self._moving:
            self._started_at = now
            # Start the first stride at a consistent point after a stationary hold.
            if obs is not None and abs(float(obs[-1])/4.) < .03 and abs(env.goal) < .01:
                env.phase = .875
        self._moving = moving
        speed = float(obs[-1])/4. if self.fast is not None else 0.
        if moving:
            self._stop_until = -1.
            self._braking_to_rest = False
        stopping = not moving and abs(env.goal) < .01
        lowering_to_stop = not moving and abs(env.goal) >= .01
        if self.fast is not None and stopping and speed > .2 and self._stop_until < 0:
            self._stop_until = now+2.
        slowing_to_stop = self.brake is None and stopping and now < self._stop_until
        accelerating = moving and now - self._started_at < 2.5
        fast_requested = self.fast is not None and requested[0] > .2 and abs(requested[1]) < .5
        # The arc controller was trained at 0.14 m/s. Brake on both skates
        # before handing it a fast glide, and retain fast braking above 0.2 m/s.
        single_requested = abs(requested[1]) > .5
        braking = self.fast is not None and abs(env.goal) < .01 and speed > .2 and single_requested
        single_glide = False
        if not single_requested:
            self._single_stage = None
            self._single_ready_since = -1.
        elif self.brake is not None and abs(env.goal) < .01:
            if self._single_stage is None and ((was_fast and speed > .18) or speed > .26):
                self._single_stage = 'brake'
                self._single_ready_since = -1.
            if self._single_stage == 'brake':
                ready = abs(speed) < .03 and -float(obs[5]) > .97 and np.linalg.norm(obs[:3]) < .1
                if not ready:
                    self._single_ready_since = -1.
                elif self._single_ready_since < 0:
                    self._single_ready_since = now
                elif now - self._single_ready_since >= .2:
                    self._single_stage = 'glide'
                    self._single_since = now
            if self._single_stage == 'glide':
                if now - self._single_since >= 2. and speed < .2 and -float(obs[5]) > .95:
                    self._single_stage = None
                else:
                    single_glide = True
            braking = self._single_stage == 'brake'
        if self.brake is not None and stopping and (abs(speed) > .025 or self._braking_to_rest):
            self._braking_to_rest = True
        learned_braking = self.brake is not None and (self._braking_to_rest or braking)
        env.command = requested
        if accelerating:
            # Reach a forward glide before turning or lifting a skate, including
            # when W+Q/E is pressed directly from rest. Preserve the user's request.
            env.command[1:] = 0.
            if fast_requested:
                env.command[0] = .18
        elif fast_requested:
            env.command[0] = min(env.command[0], .18 + .09*(now-self._started_at-2.5))
        if braking:
            env.command[0] = .14
            env.command[1:] = 0.
        if slowing_to_stop:
            # The reviewed slow controller decelerates to its trained range
            # before holding still; the fast policy adds no wheel brakes.
            env.command[:] = [.14,0.,0.]
        if fast_requested and abs(env.goal) > .01:
            env.command[0],env.command[2] = .14,0.
            self._started_at = now  # finish lowering before accelerating again
        if lowering_to_stop:
            # Keep the arc's forward glide while lowering the raised skate;
            # braking starts only after support has returned to both skates.
            env.command[:] = [.14,0.,0.]
        if learned_braking:
            env.command[:] = 0.  # trained zero-speed target; never add forces or alter physics state
        elif single_glide:
            # Settle both skates at the arc policy's trained speed before lifting.
            # A momentary speed dip during a fast stroke must not trigger a lift.
            env.command[:] = [.14*min((now-self._single_since)/.5,1.),0.,0.]
        elif self._single_stage is None and abs(env.command[1]) > .5 and abs(env.goal) < .50:
            # Ease in the arc request during the weight shift, before the knee lifts.
            # Stay above the support-leg selection threshold on either side.
            limit = .51 + .49*abs(env.goal)/.50
            env.command[1] = np.clip(env.command[1], -limit, limit)
        single = abs(env.command[1]) > .5 or abs(env.goal) > .01
        settling = now < 2.5 or accelerating
        if env.fixed_command is not None:
            env.next_resample = np.inf
        obs = env._obs()
        if learned_braking:
            env.skating_role = "rollerblade_brake"
            self._last_brake_action = self.brake.act(obs)
            return self._last_brake_action
        if single_glide:
            env.skating_role = "rollerblade_arc"
            action = self.arc.act(obs)
            blend = min((now-self._single_since)/.5,1.)
            return action if self._last_brake_action is None else blend*action+(1.-blend)*self._last_brake_action
        # Keep the one-leg balance controller through the lowering transition.
        # Both are learned servo policies; no forces or qpos are overwritten.
        if braking or (not slowing_to_stop and fast_requested and not single and not settling):
            env.skating_role = "rollerblade_fast"
            return self.fast.act(obs)
        if not slowing_to_stop and (single or settling):
            env.skating_role = "rollerblade_arc"
            return self.arc.act(obs)
        env.skating_role = "rollerblade_normal"
        return self.normal.act(obs)


def load_controller(run: Path, arc_run: Path | None = None, fast_run: Path | None = None,
                    brake_run: Path | None = None):
    candidate = brake_run or run.parent / BRAKE_RUN
    brake = load_policy(candidate) if (candidate/'model.zip').is_file() and (candidate/'vecnormalize.pkl').is_file() else None
    return RollerbladeController(load_policy(run), load_policy(arc_run or run.parent / ARC_RUN),
                                 load_policy(fast_run) if fast_run is not None else None, brake)
