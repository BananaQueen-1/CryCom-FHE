import argparse

from circuit import CIRCUIT_DIR


def generate_power_circuit(n: int) -> list[str]:
    """Circuit computing x^n from a single input x as a chain of n-1 Mul gates (depth n-1)."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    lines = ["Input"]
    for _ in range(n - 1):
        lines.append(f"Mul {len(lines)} 1")
    return lines


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Write circuits/power{n}.circuit computing x^n.")
    parser.add_argument("n", type=int, help="exponent; the circuit has multiplicative depth n-1")
    args = parser.parse_args()

    path = CIRCUIT_DIR / f"power{args.n}.circuit"
    path.write_text("\n".join(generate_power_circuit(args.n)), encoding='utf-8')
    print(f"Wrote {path} (depth {args.n - 1}).")
