import time
from pathlib import Path

LOG_FILE = Path("found_palindromes.txt")


def is_palindrome_str(s: str) -> bool:
    n = len(s)
    for i in range(n // 2):
        if s[i] != s[n - 1 - i]:
            return False
    return True


def record_match(base: int, power: int, value_str: str) -> None:
    line = f"MATCH: {base}^{power} = {value_str} (digits={len(value_str)})"
    print("\n" + line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_afk_search(start_power: int = 5, base_chunk: int = 5000, power_step: int = 1) -> None:
    """Continuously search b**k for base-10 palindromes with k >= start_power."""
    if start_power < 95:
        start_power = 95

    print(f"Starting AFK search for palindromic powers b^k (k >= {start_power})...")
    print("Press Ctrl+C to stop cleanly.\n", flush=True)

    last_log = time.perf_counter()
    checked = 0
    current_max_power = start_power
    current_max_base = 2000

    # Track already-checked (base, power) pairs via expanding bands:
    # Band s = 0, 1, 2, ... expands both power up to (start_power + s * power_step)
    # and base up to (current_max_base + s * base_chunk), testing newly added cells.
    prev_power_limit = start_power - 1
    prev_base_limit = 1

    try:
        while True:
            new_power_limit = current_max_power
            new_base_limit = current_max_base

            for k in range(start_power, new_power_limit + 1):
                # For powers >= k > prev_power_limit, test all bases b >= 2 up to new_base_limit.
                # For k <= prev_power_limit, only test newly added bases b > prev_base_limit.
                b_start = 2 if k > prev_power_limit else prev_base_limit + 1

                for b in range(b_start, new_base_limit + 1):
                    checked += 1
                    last_digit = pow(b % 10, k, 10)
                    if last_digit == 0:
                        continue

                    m = pow(b, k)
                    s = str(m)
                    if s[0] != s[-1]:
                        continue

                    if is_palindrome_str(s):
                        record_match(b, k, s)

                    now = time.perf_counter()
                    if now - last_log >= 5.0:
                        print(
                            f"[AFK alive] checked={checked:,} | "
                            f"current_range: b<= {b:,}, k<= {k} | "
                            f"last_digits={len(s)}",
                            flush=True,
                        )
                        last_log = now

            prev_power_limit = new_power_limit
            prev_base_limit = new_base_limit
            current_max_power += power_step
            current_max_base += base_chunk

    except KeyboardInterrupt:
        print(
            f"\nStopped by user. Total (b, k) pairs tested: {checked:,}. "
            f"Results saved to {LOG_FILE.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    run_afk_search(start_power=5, base_chunk=5000, power_step=1)