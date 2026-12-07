"""Pick the teacher from the MLIP_TEACHER environment variable (default: UMA).

  MLIP_TEACHER=uma-s-1p2p1               (default; needs fairchem-core, .venv)
  MLIP_TEACHER=orb-v3-conservative-omol  (Apache-2.0; needs orb-models, .venv-orb)
  MLIP_TEACHER=orbmol-v2

Every teacher is called as T([atoms, ...]) -> [(energy_eV, forces_eV_per_A), ...].
"""
import os

DEFAULT = "uma-s-1p2p1"
_ORB_CACHE = {}


def teacher_name():
    return os.environ.get("MLIP_TEACHER", DEFAULT)


def make_teacher(fixed_composition=False, threads=1, name=None):
    """fixed_composition: the caller evaluates one molecule repeatedly (MD, optimization),
    which lets UMA use its merged+compiled fast path. Orb has a single mode."""
    name = name or teacher_name()
    if name.startswith("orb"):
        # Orb has one inference mode for every composition: reuse one instance per process.
        # (Callers built a fresh teacher per molecule for UMA's per-composition fast path;
        # for Orb that reloads the checkpoint each time and grows worker memory.)
        key = (name, threads)
        if key not in _ORB_CACHE:
            from teacher.orb import OrbTeacher
            _ORB_CACHE[key] = OrbTeacher(name=name, threads=threads)
        return _ORB_CACHE[key]
    from teacher.uma import Teacher
    return Teacher(name=name, threads=threads, settings="multigpu" if fixed_composition else "batch")
