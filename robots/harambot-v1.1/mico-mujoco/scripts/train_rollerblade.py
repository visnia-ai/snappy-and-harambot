"""Train a distinct Harambot v1.1 rollerblading policy using the existing PPO engine.

CPU: --backend cpu; GPU (default): isolated frozen directory, --terrain flat.
Profiles: standard, --fast, or --brake (requires recorded braking reset states).
No changes to ordinary task routing or saved policies.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
from mico.rollerblade import RollerbladeEnv,skating_config


def main():
    braking = '--brake' in sys.argv
    if braking:
        sys.argv.remove('--brake')
    fast = '--fast' in sys.argv
    if braking and fast:
        raise SystemExit('Choose --brake or --fast')
    if fast:
        sys.argv.remove('--fast')
        from mico.rollerblade_fast import FastRollerbladeEnv, fast_skating_config
        env_class, config_factory = FastRollerbladeEnv, fast_skating_config
    else:
        env_class, config_factory = RollerbladeEnv, skating_config
    if braking:
        from mico.rollerblade_brake import BrakeRollerbladeEnv, braking_config
        env_class, config_factory = BrakeRollerbladeEnv, braking_config
    backend='gpu'
    if '--backend' in sys.argv:
        i=sys.argv.index('--backend');backend=sys.argv[i+1];del sys.argv[i:i+2]
    if backend not in ('cpu','gpu'):
        raise SystemExit('--backend must be cpu or gpu')
    if '--task' not in sys.argv:
        sys.argv.extend(['--task','rollerblade'])
    elif sys.argv[sys.argv.index('--task')+1]!='rollerblade':
        raise SystemExit('This trainer is exclusively for rollerblade')
    if backend=='gpu':
        import train_mjx as trainer
        from mico.rollerblade_mjx import RollerbladeMjx
        if braking:
            from mico.rollerblade_brake_mjx import BrakeRollerbladeMjx
            trainer.MicoWalkMjx=BrakeRollerbladeMjx
        elif fast:
            from mico.rollerblade_fast_mjx import FastRollerbladeMjx
            trainer.MicoWalkMjx=FastRollerbladeMjx
        else:
            trainer.MicoWalkMjx=RollerbladeMjx
        if '--terrain' not in sys.argv:
            sys.argv.extend(['--terrain','flat'])
    else:
        import train as trainer
        from stable_baselines3.common.monitor import Monitor
        trainer.make_env=lambda index,stream_path,task: lambda: Monitor(
            env_class(config_factory(),stream_path=None,stream_index=index))
        # The standard stream has robot-only nq; skating uses six additional joints.
        if '--no-stream' not in sys.argv:
            sys.argv.append('--no-stream')
    trainer.TASKS=('rollerblade',)
    trainer.task_config=lambda task,**kw: config_factory(**kw)
    trainer.main()


if __name__=='__main__':
    main()
