import argparse

from circuit.circuit import CIRCUIT_DIR, PROJECT_ROOT, existing, parse_circuit, parse_line, resolve
from parties.Alice import Alice
from parties.Bob import Bob
from scheme.scheme import LeveledGSW, BootstrappedGSW, ExperimentalLeveledGSW, ExperimentalBootstrappedGSW
from scheme.setup import LeveledInsecureSetup, BootstrappedInsecureSetup

SCHEMES = ["leveled", "bootstrapped", "experimental"]
PLOT_DIR = PROJECT_ROOT / "plots"


def make_schemes(name):
    """The schemes to run, by name. Experimental runs leveled and bootstrapped side by side to compare their noise."""
    match name:
        case "leveled":
            return {"leveled": LeveledGSW(LeveledInsecureSetup())}
        case "bootstrapped":
            return {"bootstrapped": BootstrappedGSW(LeveledGSW(BootstrappedInsecureSetup()))}
        case "experimental":
            # Both use the same parameters, so their noise is measured against the same limit
            setup = BootstrappedInsecureSetup()
            return {"leveled": ExperimentalLeveledGSW(setup),
                    "bootstrapped": ExperimentalBootstrappedGSW(LeveledGSW(setup))}


def bit(value: str) -> int:
    if value not in ("0", "1"):
        raise argparse.ArgumentTypeError(f"inputs must be bits (0 or 1), got {value!r}")
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Alice encrypts her inputs, Bob adds his and evaluates the circuit homomorphically, Alice decrypts.",
        epilog="example: python main.py bloodtype.circuit --alice 1 0 1 --bob 0 1 0 --scheme experimental --plot")
    parser.add_argument("circuit", help=f"circuit file, either a path or a name in {CIRCUIT_DIR}")
    parser.add_argument("--alice", type=bit, nargs="*", default=[], metavar="BIT",
                        help="Alice's input bits, the first inputs of the circuit")
    parser.add_argument("--bob", type=bit, nargs="*", default=[], metavar="BIT",
                        help="Bob's input bits, the inputs after Alice's")
    parser.add_argument("--scheme", choices=SCHEMES, default="leveled",
                        help="leveled GSW, bootstrapped GSW, or both with noise tracking (default: leveled)")
    parser.add_argument("--plot", nargs="?", const="", default=None, metavar="FILE",
                        help="experimental only: plot the noise per gate, shown in a window, or saved to FILE if given "
                             f"(a bare file name is saved in {PLOT_DIR})")
    args = parser.parse_args()

    if args.plot is not None and args.scheme != "experimental":
        parser.error("--plot requires --scheme experimental, the other schemes do not track noise")
    args.circuit = existing(args.circuit, CIRCUIT_DIR, "circuit")

    n_inputs = sum(parse_line(line)[0] == "Input" for line in args.circuit.read_text(encoding="utf-8").splitlines())
    if len(args.alice) + len(args.bob) != n_inputs:
        parser.error(f"{args.circuit.name} has {n_inputs} inputs, but got {len(args.alice)} from Alice "
                     f"and {len(args.bob)} from Bob")
    return args


def plaintext_result(circuit_path, inputs):
    """Evaluates the circuit on the plaintext bits, as a reference for the encrypted result."""
    state = {}
    for gate in parse_circuit(circuit_path, inputs):
        state = gate.apply(state)
    return state[len(state)] % 2


def plot_noise(leveled_records, records, q, file, circuit_name):
    import matplotlib
    import matplotlib.pyplot as plt

    if not file and matplotlib.get_backend().lower() == "agg":
        # No GUI toolkit (e.g. Tk or Qt) is installed, so a window cannot be shown: save the plot instead
        file = f"noise_{circuit_name}.png"
        print("No GUI backend for matplotlib available, so the plot is saved instead of shown")
    if file:
        # A bare file name goes into the plot directory, a path is used as given
        file = resolve(file, PLOT_DIR)
        file.parent.mkdir(parents=True, exist_ok=True)

    gates = [r["gate"] for r in records]
    fig, (ax, ax_dec) = plt.subplots(2, 1, figsize=(10, 9))

    # Top: the noise of every gate of the circuit, leveled, and bootstrapped before and after its refresh
    ax.plot([r["gate"] for r in leveled_records], [max(r["error"], 1) for r in leveled_records], marker="o",
            label="leveled, no bootstrapping")
    ax.plot(gates, [max(r["before bootstrapping error"], 1) for r in records], marker="o",
            label="bootstrapped, before bootstrapping")
    ax.plot(gates, [max(r["after bootstrapping error"], 1) for r in records], marker="o",
            label="bootstrapped, after bootstrapping")
    ax.axhline(q / 4, color="red", label="decryption limit q/4")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("gate")
    ax.set_ylabel("noise")
    ax.set_title("Noise per gate, leveled against bootstrapping after every gate")
    ax.legend()

    # Bottom: the noise on each wire inside the decryption circuit, averaged over all bootstraps.
    # Wires without noise (trivial encryptions of known bits) are left out, and the decryption circuits have
    # different sizes, so each wire is averaged over the bootstraps where it exists and has noise.
    noise_per_wire = {}
    for r in records:
        for wire, e in enumerate(r["decryption noise"]):
            if e != 0:
                noise_per_wire.setdefault(wire, []).append(e)
    wires = sorted(noise_per_wire)
    ax_dec.plot(wires, [sum(noise_per_wire[w]) / len(noise_per_wire[w]) for w in wires], marker=".",
                label="average noise over all bootstraps")
    ax_dec.axhline(q / 4, color="red", label="decryption limit q/4")
    ax_dec.set_yscale("log", base=2)
    ax_dec.set_xlabel("wire in the decryption circuit (evaluation order)")
    ax_dec.set_ylabel("noise")
    ax_dec.set_title("Average noise inside the decryption circuit, wires without noise left out")
    ax_dec.legend(loc="upper left")
    fig.tight_layout()
    if file:
        fig.savefig(file)
        print(f"Saved plot to {file}")
    else:
        plt.show()


def run(scheme, args):
    """Alice encrypts her inputs, Bob adds his and evaluates the circuit, and Alice decrypts the result."""
    alice = Alice(scheme, args.alice)
    bob = Bob(scheme, args.circuit, args.bob)
    bob.receive_public_key_and_inputs(*alice.send_public_key_and_inputs())
    # The experimental schemes need the secret key to measure the noise
    return alice.decrypt_result(bob.eval_circuit(alice.sk if args.scheme == "experimental" else None))


def main():
    args = parse_args()
    schemes = make_schemes(args.scheme)
    expected = plaintext_result(args.circuit, args.alice + args.bob)

    wrong = []
    for name, scheme in schemes.items():
        print(f"Running {name} GSW")
        result = run(scheme, args)
        print(f"{name} result: {result} (plaintext evaluation: {expected})")
        if result != expected:
            wrong.append(name)

    if args.plot is not None:
        plot_noise(schemes["leveled"].records, schemes["bootstrapped"].records, schemes["leveled"].setup.q,
                   args.plot, args.circuit.stem)
    if wrong:
        raise SystemExit(f"error: the {' and '.join(wrong)} result does not match the plaintext evaluation")


if __name__ == '__main__':
    main()
