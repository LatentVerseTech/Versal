"""One CPU statistics preparation per job, followed by all-node cache checks.

Each node runs one instance before torchrun. TCPStore is independent of the
training rendezvous and is destroyed before GPU processes are launched.
"""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def option(command, flag):
    return command[command.index(flag) + 1]


def request_signature(command):
    import yaml
    from data.verse.sources import load_dataset_sources

    config_path = Path(option(command, '--dataset-config')).resolve()
    group_name = option(command, '--dataset-group')
    config = yaml.safe_load(config_path.read_text())
    sources, _ = load_dataset_sources(config[group_name]['dataset_list_file'], config_path.parent)
    # Worker counts can differ by node. All semantic CLI settings must agree.
    arguments = command[command.index('--dataset-config'):]
    normalized = []
    index = 0
    while index < len(arguments):
        if arguments[index] == '--num-workers':
            index += 2
        else:
            normalized.append(arguments[index])
            index += 1
    payload = dict(config=config, sources=sources, arguments=normalized)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run(command, *, nnodes, rank, host, port, timeout):
    from torch.distributed import TCPStore

    if nnodes < 2 or not 0 <= rank < nnodes:
        raise ValueError('Distributed statistics require nnodes >= 2 and 0 <= rank < nnodes')
    print(f'Statistics coordination: node {rank}/{nnodes}, {host}:{port}; node 0 prepares the cache', flush=True)
    store = TCPStore(host, port, nnodes, rank == 0,
                     timeout=timedelta(seconds=timeout), wait_for_workers=True)

    def put(key, value):
        store.set(key, json.dumps(value))

    def get(key):
        return json.loads(store.get(key).decode())

    try:
        request = dict(signature=request_signature(command))
    except Exception as error:
        request = dict(error=f'{type(error).__name__}: {error}')
    put(f'request/{rank}', request)
    if rank == 0:
        try:
            requests = [get(f'request/{i}') for i in range(nnodes)]
            errors = {i: item['error'] for i, item in enumerate(requests) if 'error' in item}
            if errors:
                raise RuntimeError(f'Invalid statistics requests: {errors}')
            if len({item['signature'] for item in requests}) != 1:
                raise RuntimeError('Statistics config, datasets, output path or sampling options differ between nodes')
            subprocess.run(command, check=True)
            output = Path(option(command, '--output'))
            result = dict(sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        except Exception as error:
            result = dict(error=f'{type(error).__name__}: {error}')
        put('prepared', result)
    result = get('prepared')
    try:
        if 'error' in result:
            raise RuntimeError(result['error'])
        if rank != 0:
            # Followers may validate but must never rescan or overwrite the cache.
            check = [arg for arg in command if arg != '--force'] + ['--check-only']
            subprocess.run(check, check=True)
        output = Path(option(command, '--output'))
        if hashlib.sha256(output.read_bytes()).hexdigest() != result['sha256']:
            raise RuntimeError('Statistics cache differs from node 0; check shared storage paths')
        checked = dict(ok=True)
    except Exception as error:
        checked = dict(error=f'{type(error).__name__}: {error}')
    put(f'checked/{rank}', checked)
    if rank == 0:
        results = [get(f'checked/{i}') for i in range(nnodes)]
        errors = {i: item['error'] for i, item in enumerate(results) if 'error' in item}
        put('finished', dict(errors=errors))
    finished = get('finished')
    put(f'ack/{rank}', True)
    if rank == 0:
        # Keep the TCP server alive until every peer has received the final status.
        for i in range(nnodes):
            get(f'ack/{i}')
    if finished['errors']:
        raise RuntimeError(f'Statistics preflight failed: {finished["errors"]}')
    print(f'Statistics ready on all {nnodes} nodes; node {rank} can launch training', flush=True)


def main():
    if len(sys.argv) < 3 or sys.argv[1] != '--':
        raise SystemExit('Usage: distributed_stats.py -- PYTHON -m data.verse.prepare_unified_stats ...')
    run(sys.argv[2:], nnodes=int(os.environ['NNODES']), rank=int(os.environ['NODE_RANK']),
        host=os.environ['MASTER_ADDR'], port=int(os.environ['STATS_COORD_PORT']),
        timeout=int(os.environ.get('STATS_COORD_TIMEOUT', '86400')))


if __name__ == '__main__':
    main()
