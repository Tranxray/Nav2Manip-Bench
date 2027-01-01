"""Explicit test-only single clean contract; production retention stays intact."""
import json
import math
import os
from pathlib import Path
import re

ENV = 'MOMANIP_SINGLE_CLEAN_BENCHMARK'
KEY = 'performance_benchmark'


def validate(value):
    base = {'protocol', 'case_id', 'seed', 'execution_purpose'}
    v2 = isinstance(value, dict) and value.get('protocol') == 'single_clean_v2'
    if (not isinstance(value, dict) or set(value) != base | ({'sampling_budget'} if v2 else set())
            or value['protocol'] not in ('single_clean_v1', 'single_clean_v2') or value['execution_purpose'] != 'test'
            or not isinstance(value['case_id'], str)
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value['case_id'])
            or type(value['seed']) is not int or value['seed'] < 0):
        raise ValueError('Invalid test-only single clean benchmark contract')
    if v2:
        budget = value['sampling_budget']
        if (not isinstance(budget, dict) or set(budget) != {'wall_pose_centers', 'wall_pose_timeout_s'}
                or type(budget['wall_pose_centers']) is not int or budget['wall_pose_centers'] < 1
                or type(budget['wall_pose_timeout_s']) not in (int, float)
                or not math.isfinite(budget['wall_pose_timeout_s']) or budget['wall_pose_timeout_s'] <= 0):
            raise ValueError('Invalid fixed candidate sampling budget')
    return value


def runtime_contract():
    raw = os.environ.get(ENV, '')
    return validate(json.loads(raw)) if raw else None


def platform_sampling_budget(config):
    """Explicit benchmark work limit; a time limit must fail, never redraw."""
    contract = runtime_contract()
    budget = contract.get('sampling_budget') if contract else None
    if budget and (config.platform_wall_spawn_max_attempts != budget['wall_pose_centers']
                   or config.clutter_reset_wall_pose_timeout_s != budget['wall_pose_timeout_s']):
        raise ValueError('Actual platform sampling budget differs from the test contract')
    return budget


def metric_fields():
    contract = runtime_contract()
    return {KEY: contract} if contract else {}


def is_benchmark_episode(init, expected=None):
    if not isinstance(init, dict) or not init.get(KEY):
        return False
    contract = validate(init[KEY])
    if expected is None or contract != validate(expected):
        raise ValueError('Benchmark episode requires its explicit matching test contract')
    if init.get('episode_variant') != 'clean':
        raise ValueError('Single clean benchmark cannot contain recovery')
    return True


def configure(task, config):
    value = task.get('single_clean_benchmark')
    if value is None:
        if config.get('single_clean_benchmark') or config.get('env', {}).get(ENV):
            raise ValueError('Benchmark must be explicitly enabled by the test task')
        config.setdefault('env', {})[ENV] = ''  # mask reused tmux/parent environment
        return
    validate(value)
    c, r = config.get('collection', {}), config.get('resources', {})
    if (task.get('execution_purpose') != 'test' or task.get('backend') != 'local'
            or task.get('parallel') != {'producers': 1, 'renderers': 1}
            or c.get('episodes_per_scene') != 1 or c.get('max_attempts_per_worker') != 1
            or c.get('recovery_enabled') is not False or c.get('seed') != value['seed']
            or config.get('task', {}).get('config', {}).get('recovery_enabled') is not False
            or r.get('episode_parallelism_per_gpu') != 1 or r.get('render_parallelism_per_gpu') != 1):
        raise ValueError('Single clean benchmark requires local test C1R1, one attempt and recovery disabled')
    config['single_clean_benchmark'] = value
    if budget := value.get('sampling_budget'):
        actual = config['task']['config']
        if (actual.get('platform_wall_spawn_max_attempts') != budget['wall_pose_centers']
                or actual.get('clutter_reset_wall_pose_timeout_s') != budget['wall_pose_timeout_s']):
            raise ValueError('Resolved sampling budget differs from the test contract')
    # The repository's preserved outputs link can point at historical OSS data.
    # Keep generated cleanup worlds in this round's durable CPFS run instead.
    config['task']['config']['scene_cleanup_cache_root'] = str(
        Path(task['run_dir'])/'runtime-cache/scene-cleanup')
    config.setdefault('env', {})[ENV] = json.dumps(value, sort_keys=True)
