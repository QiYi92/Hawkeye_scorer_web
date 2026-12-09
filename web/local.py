"""Run the local web debugger and the embedded scoring worker together."""
import os
import signal
import subprocess
import sys

import uvicorn


def exit_on_sigterm(_signum, _frame):
    # Uvicorn replays SIGTERM after shutdown. Unwind this launcher to reap the worker.
    raise SystemExit(0)


def main(port=8016):
    # Reserve the web port before starting a worker that may claim queued jobs.
    config = uvicorn.Config(
        'web.app:app', host='127.0.0.1', port=port, proxy_headers=False,
        timeout_graceful_shutdown=5,
    )
    with config.bind_socket() as listener:
        options = (
            {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == 'nt' else {'start_new_session': True}
        )
        worker = subprocess.Popen([sys.executable, '-m', 'web.worker'], **options)
        previous_sigterm = signal.signal(signal.SIGTERM, exit_on_sigterm)
        try:
            uvicorn.Server(config).run(sockets=[listener])
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
            if worker.poll() is None:
                try:
                    worker.send_signal(signal.CTRL_BREAK_EVENT if os.name == 'nt' else signal.SIGINT)
                    worker.wait(timeout=8)
                except (OSError, subprocess.TimeoutExpired):
                    worker.kill()
                    worker.wait()


if __name__ == '__main__':
    main()
