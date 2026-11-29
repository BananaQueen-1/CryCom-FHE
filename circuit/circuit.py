import argparse
from pathlib import Path

from circuit.gate import Gate, Input, Add, Mul, MulC, Not

PROJECT_ROOT = Path(__file__).parent.parent
CIRCUIT_DIR = PROJECT_ROOT / "test" / "circuits"

def parse_circuit(filepath: Path, input_values) -> list[Gate]:
    with open(filepath, 'r', encoding='utf-8') as file:
        circuit: list[tuple[str, list[int]]] = [parse_line(line) for line in file.read().splitlines()]
        return [create_gate(name, i, args, input_values) for i, (name, args) in enumerate(circuit, start=1)]

def parse_line(line: str) -> tuple[str, list[int]]:
    values = line.split(' ')
    name = values[0]
    args = [int(arg) for arg in values[1:]]
    return name, args

def create_gate(name: str, gate_number: int, args: list[int], inputs) -> Gate:
    match name:
        case 'Input': return Input(gate_number, inputs[gate_number-1])
        case 'Add': return Add(gate_number, args)
        case 'Mul': return Mul(gate_number, args)
        case 'MulC': return MulC(gate_number, args)
        case 'Not': return Not(gate_number, int(args[0]))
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