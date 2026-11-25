import argparse
from pathlib import Path

from gate import Gate, Input, Add, Mul, MulC

PROJECT_ROOT = Path(__file__).parent
CIRCUIT_DIR = PROJECT_ROOT / "circuits"

def parse_circuit(filepath: Path, input_values, protocol, q, v = None) -> list[Gate]:
    # TODO here v is given to Bob, should probably not be in the final version. It seems it is only used to print error.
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