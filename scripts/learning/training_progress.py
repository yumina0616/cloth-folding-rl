import sys
import time


def format_time(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def progress(iterable, total, label):
    start = time.monotonic()
    last_print = start
    interactive = sys.stdout.isatty()

    print(f"[{label}] 0/{total} (0.0%)", flush=True)

    for count, item in enumerate(iterable, 1):
        yield item

        now = time.monotonic()

        if count == total or now - last_print >= 5:
            elapsed = now - start
            eta = elapsed / count * (total - count)
            ratio = count / max(total, 1)

            filled = min(25, int(ratio * 25))
            bar = "#" * filled + "-" * (25 - filled)

            message = (
                f"[{label}] [{bar}] "
                f"{count}/{total} ({ratio * 100:.1f}%) "
                f"Elapsed={format_time(elapsed)} "
                f"ETA={format_time(eta)}"
            )

            print(
                message,
                end="\n" if count == total or not interactive else "\r",
                flush=True,
            )

            last_print = now
