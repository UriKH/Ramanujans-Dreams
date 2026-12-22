import json
import os
import pickle as pkl
from typing import Any, Generator, Callable, Optional
from .formats import Formats
import shutil
from contextlib import contextmanager


def _json_ready(data: Any) -> Any:
    """
    Recursively converts supported objects to JSON-serializable payloads: objects with ``to_json`` (or
    ``to_json_obj``) are converted by it, dict keys become strings, tuples become lists; anything else is returned
    unchanged.
    :param data: Object to convert.
    :return: The JSON-ready payload.
    """
    if hasattr(data, "to_json"):
        return data.to_json()
    if hasattr(data, "to_json_obj"):
        return data.to_json_obj()
    if isinstance(data, dict):
        return {str(k): _json_ready(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_json_ready(v) for v in data]
    if isinstance(data, tuple):
        return [_json_ready(v) for v in data]
    return data


class Exporter:
    """
    A utility class for exporting data into files as pickle, JSON or JSON-Lines.
    """

    @classmethod
    def export(
        cls,
        root: str,
        f_name: str = None,
        exists_ok: bool = True,
        clean_exists: bool = False,
        fmt: Formats = Formats.PICKLE,
        data: Any = None
    ):
        """
        Exports data into a file in a specific format.
        Note that there is no checking that the data could be written in this format.
        With ``f_name`` the data goes into one file ``<root>/<f_name>.<fmt>``. Without it, ``data`` must be a dict or
        list and each element is exported recursively into its own file in ``root`` (named ``<key>_<i>`` for a dict,
        ``<i>`` for a list, counted from 1).
        For JSONL, ``data`` is an iterable of records; each is written with its ``to_json_line()`` when it has one,
        otherwise as ``json.dumps`` of its JSON-ready form.
        :param root: Directory in which to create the file(s); created when missing.
        :param f_name: Exported data file name, without extension.
        :param exists_ok: If false, raises when the target file (with ``f_name``) or directory (without it) exists.
            Without ``f_name`` the check runs after ``root`` was created, so ``exists_ok=False`` always raises there.
        :param clean_exists: Without ``f_name``: removes the directory with all its files first.
        :param fmt: The chosen format to export to.
        :param data: Data to export.
        :raises FileExistsError: When the target exists and ``exists_ok`` is false.
        :raises TypeError: When JSONL data is not iterable, or ``data`` is not a dict or list without ``f_name``.
        """
        # make sure the root directory is valid
        os.makedirs(root, exist_ok=True)

        # if as a single file named f_name
        if f_name:
            # cleanup if needed
            path = os.path.join(root, f_name + '.' + fmt.value)
            if os.path.exists(path) and not exists_ok:
                raise FileExistsError(f"File {path} already exists")

            # write to file
            match fmt:
                case Formats.PICKLE:
                    with open(path, "wb") as f:
                        pkl.dump(data, f)
                case Formats.JSON:
                    with open(path, "w") as f:
                        json.dump(_json_ready(data), f, indent=4)
                case Formats.JSONL:
                    # JSON-Lines: one record per line.  ``data`` must be iterable.
                    # Each item is written via its ``to_json_line()`` method if
                    # present (DTOs), otherwise via ``json.dumps(_json_ready(item))``.
                    if not hasattr(data, "__iter__"):
                        raise TypeError(
                            f"JSONL export expects an iterable of records, got {type(data)}"
                        )
                    with open(path, "w") as f:
                        for item in data:
                            line = (
                                item.to_json_line()
                                if hasattr(item, "to_json_line")
                                else json.dumps(_json_ready(item))
                            )
                            f.write(line + "\n")
        else:
            # cleanup if needed
            if os.path.isdir(root) and not exists_ok:
                raise FileExistsError(f"File {root} already exists")
            elif os.path.exists(root) and clean_exists:
                shutil.rmtree(root)
            elif not isinstance(data, dict | list):
                raise TypeError(f"data must be a dict or list, got {type(data)}")

            if isinstance(data, dict):
                for i, (k, v) in enumerate(data.items()):
                    cls.export(root, f'{k}_{i+1}', exists_ok=exists_ok, fmt=fmt, data=v)
            elif isinstance(data, list):
                for i, v in enumerate(data):
                    cls.export(root, f'{i+1}', exists_ok=exists_ok, fmt=fmt, data=v)

    @classmethod
    @contextmanager
    def export_stream(
            cls,
            root: str,
            exists_ok: bool = True,
            clean_exists: bool = False,
            fmt: Formats = Formats.PICKLE,
    ) -> Generator[Callable[[Any, Optional[str]], None], None, None]:
        """
        Context manager for exporting a stream of data chunks.
        Yields a function ``write_chunk(data, path_inject=None)`` that writes ``data`` to the next file
        ``chunk_<n>`` (``n`` counted from 0, zero-padded to 10 digits), in ``root`` or in its sub-directory
        ``path_inject``.
        :param root: Directory to store the streamed data in.
        :param exists_ok: If false, raises when the directory exists and is not empty.
        :param clean_exists: If true, removes the already existing directory with all its files first.
        :param fmt: Format to save the data in.
        :raises FileExistsError: When the directory exists, is not empty, and ``exists_ok`` is false.
        :return: Context manager yielding the chunk writer.
        """
        # Prepare the directory
        if os.path.exists(root):
            if clean_exists:
                shutil.rmtree(root)
                os.makedirs(root)
            elif not exists_ok:
                # Check if the directory is empty, otherwise raises an error if exists_ok is False
                if os.listdir(root):
                    raise FileExistsError(f"Directory {root} already exists and is not empty")
        else:
            os.makedirs(root)

        chunk_id = 0

        def write_chunk(data: Any, path_inject: Optional[str] = None) -> None:
            """
            Writes one chunk to the next numbered file.
            :param data: Data of the chunk.
            :param path_inject: Optional sub-directory of ``root`` to write the chunk into.
            """
            nonlocal chunk_id

            filename = f"chunk_{chunk_id:010d}"

            cls.export(
                root=root if not path_inject else os.path.join(root, path_inject),
                f_name=filename,
                exists_ok=True,
                fmt=fmt,
                data=data
            )
            chunk_id += 1

        try:
            yield write_chunk
        finally:
            pass
