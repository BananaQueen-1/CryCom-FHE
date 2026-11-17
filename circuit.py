import argparse
from pathlib import Path

from gate import Gate, Input, Add, Mul, MulC

PROJECT_ROOT = Path(__file__).parent
CIRCUIT_DIR = PROJECT_ROOT / "circuits"

def parse_circuit(filepath: Path, input_values, protocol, v,q) -> list[Gate]:
    with open(filepath, 'r', encoding='utf-8') as file:
        circuit: list[tuple[str, list[int]]] = [parse_line(line) for line in file.read().splitlines()]
        return [create_gate(name, i, args, input_values, protocol, v, q) for i, (name, args) in enumerate(circuit, start=1)]

def parse_line(line: str) -> tuple[str, list[int]]:
    values = line.split(' ')
    name = values[0]
    args = [int(arg) for arg in values[1:]]
    return name, args

def create_gate(name: str, gate_number: int, args: list[int], inputs, protocol, v, q) -> Gate:
    match name:
        case 'Input': return Input(gate_number, inputs[gate_number-1], protocol)
        case 'Add': return Add(gate_number, args, protocol)
        case 'Mul': return Mul(gate_number, args, protocol, v, q)
        case 'MulC': return MulC(gate_number, args, protocol)
        case _: raise ValueError(f"Unknown gate: {name} at gate number: {gate_number}")

def resolve(name: str, default_dir: Path) -> Path:
    """A bare filename is looked up in default_dir; anything with a directory
    component (or an absolute path) is used exactly as given."""
    candidate = Path(name)
    if candidate.is_absolute() or len(candidate.parts) > 1:
        return candidate
    return default_dir / candidate

def existing(name: str, default_dir: Path, what: str) -> Path:
    """Resolve name and exit with a message naming the resolved path if it is not a file."""
    path = resolve(name, default_dir)
    if not path.is_file():
        raise SystemExit(f"error: {what} not found: {path}")
    return path

def main():
    parser = argparse.ArgumentParser(description="Run homomorphic circuit evaluation")
    parser.add_argument("circuit",
                        help=f"circuit file; a bare name is looked up in {CIRCUIT_DIR.relative_to(PROJECT_ROOT)}")
    args = parser.parse_args()

    circuit_path = existing(args.circuit, CIRCUIT_DIR, "circuit file")

    print(f"circuit: {circuit_path}")

    gates = parse_circuit(circuit_path)

    state = {}
    for gate in gates:
        state = gate.apply(state)

    print(f"Result was: {state[len(gates) - 1]}")

if __name__ == '__main__':
    main()