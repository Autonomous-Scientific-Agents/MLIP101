"""Single-core latency of trained students: raw E+F call and full ASE MD step, vs molecule size."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from rdkit import Chem
from rdkit.Chem import AllChem
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from student.calculator import StudentCalculator

SMI = {"ethanol (9)": "CCO", "benzamide (16)": "NC(=O)c1ccccc1", "aspirin (21)": "CC(=O)Oc1ccccc1C(=O)O",
       "ibuprofen (33)": "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "40 atoms": "CCOC(=O)c1ccc(NC(=O)CCCC)cc1C"}
torch.set_num_threads(1)
for ck in sys.argv[1:]:
    calc = StudentCalculator(ck, threads=1)
    for name, smi in SMI.items():
        m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=1); AllChem.MMFFOptimizeMolecule(m)
        a = Atoms([x.GetAtomicNum() for x in m.GetAtoms()], positions=m.GetConformer().GetPositions()); a.calc = calc
        MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(0))
        md = VelocityVerlet(a, 0.5 * units.fs)
        md.run(100)  # compile + warm-up
        t = time.perf_counter(); md.run(3000); t_md = (time.perf_counter() - t) / 3000
        t = time.perf_counter()
        for _ in range(3000): calc.student(a.numbers, a.positions)
        t_raw = (time.perf_counter() - t) / 3000
        print(f"{ck.split('/')[1]:12s} {name:15s} {len(a):3d} atoms: E+F {t_raw*1e3:6.3f} ms | MD step {t_md*1e3:6.3f} ms", flush=True)
