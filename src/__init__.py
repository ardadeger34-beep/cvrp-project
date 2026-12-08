import os as _os

_ga_src = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "GA_kod", "src")
if _os.path.isdir(_ga_src):
    __path__.append(_ga_src)
