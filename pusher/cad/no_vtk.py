"""Let cadquery load on a PC where VTK cannot.

cadquery imports VTK (its on-screen display toolkit) as soon as it is imported, although Helmet Pusher never uses
it.  Windows Application Control can block VTK's DLLs.  When VTK fails to load, empty stand-in modules are put in
its place so that cadquery's import lines succeed; nothing blocked is loaded.  When VTK loads, nothing changes.
"""
import importlib.abc
import importlib.machinery
import sys
import types


class _Stand(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (), {})
        setattr(self, name, cls)
        return cls


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("vtk", "vtkmodules"):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stand(spec.name)

    def exec_module(self, module):
        pass


def install_if_needed() -> bool:
    """True when the stand-ins were put in place."""
    try:
        import vtk  # noqa: F401
        return False
    except ImportError as e:
        for name in [m for m in sys.modules if m.split(".")[0] in ("vtk", "vtkmodules")]:
            del sys.modules[name]
        sys.meta_path.insert(0, _Finder())
        print(f"Note: VTK could not be loaded ({e}). Helmet Pusher does not need it and carries on without it.",
              file=sys.stderr, flush=True)
        return True
