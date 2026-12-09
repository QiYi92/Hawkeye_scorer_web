"""In-place terminal progress for video input and per-frame work."""
from contextlib import ExitStack, contextmanager
from threading import Lock

from tqdm import tqdm


@contextmanager
def frame_progress(stage, totals):
    with ExitStack() as stack:
        yield {
            label: stack.enter_context(tqdm(
                total=total, desc=f'{stage} · {label}', unit='帧',
                dynamic_ncols=True, disable=None, leave=False,
            ))
            for label, total in totals.items()
        }


@contextmanager
def media_progress(label, total, *, show_counts=False):
    if total is None:
        bar_format = '{desc}: {n:.2f} 秒{postfix}'
        timing = ' [{elapsed}]'
    else:
        bar_format = '{l_bar}{bar}| {n:.2f}/{total:g} 秒{postfix}'
        timing = ' [{elapsed}<{remaining}]'
    if not show_counts:
        bar_format += timing
    labels = ('待处理', '处理队列', '已记录')
    counts = [0 if show_counts else None for _ in labels]
    lock = Lock()

    def format_counts():
        return ', '.join(f'{name} {count} 段' for name, count in zip(labels, counts) if count is not None)

    with tqdm(total=total, desc=label, unit='秒', bar_format=bar_format,
              postfix=format_counts(), dynamic_ncols=True, disable=None, miniters=1) as bar:
        def update(seconds=None, queued=None, *, processing=None, recorded=None):
            with lock:
                if callable(queued):
                    queued = queued()
                changed = False
                for index, value in enumerate((queued, processing, recorded)):
                    if value is not None and value != counts[index]:
                        counts[index] = value
                        changed = True
                if changed:
                    bar.set_postfix_str(format_counts(), refresh=False)
                refreshed = seconds is not None and bar.update(seconds - bar.n)
                if changed and not refreshed:
                    bar.refresh()

        yield update
