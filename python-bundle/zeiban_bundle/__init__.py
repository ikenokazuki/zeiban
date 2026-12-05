"""The model data for zeiban: zeiban.bin and zeiban.json (see NOTICE in this folder for third-party terms).

    import zeiban_bundle
    zeiban_bundle.path()   # the folder to pass to zeiban
"""
import os

__all__ = ['path']


def path():
    """The folder that holds zeiban.bin and zeiban.json."""
    return os.path.dirname(os.path.abspath(__file__))
