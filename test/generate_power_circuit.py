import argparse

from circuit.circuit import CIRCUIT_DIR


def generate_power_circuit(n: int, associativity: str = "left") -> list[str]:
    """
    Circuit computing x^n from a single input x as a chain of n-1 Mul gates (depth n-1).

    left:  ((x * x) * x) * x  -> "Mul {prev} 1", the accumulated product is the left operand
    right: x * (x * (x * x))  -> "Mul 1 {prev}", the accumulated product is the right operand
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if associativity not in ("left", "right"):
        raise ValueError(f"associativity must be 'left' or 'right', got {associativity}")
    lines = ["Input"]
    for _ in range(n - 1):
        prev = len(lines)
        lines.append(f"Mul {prev} 1" if associativity == "left" else f"Mul 1 {prev}")
    return lines


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Write circuits/power{n}_{left,right}.circuit computing x^n.")
    parser.add_argument("n", type=int, help="exponent; the circuit has multiplicative depth n-1")
    parser.add_argument("--assoc", choices=["left", "right", "both"], default="both",
                        help="which associativity to generate (default: both)")
    args = parser.parse_args()

    for associativity in (["left", "right"] if args.assoc == "both" else [args.assoc]):
        path = CIRCUIT_DIR / f"power{args.n}_{associativity}.circuit"
        if path.exists():
            print(f"{path} already exists, not overwriting.")
            continue
        path.write_text("\n".join(generate_power_circuit(args.n, associativity)), encoding='utf-8')
        print(f"Wrote {path} ({associativity} associative, depth {args.n - 1}).")
