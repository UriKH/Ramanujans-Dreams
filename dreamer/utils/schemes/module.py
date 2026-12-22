from abc import ABC, abstractmethod
from inspect import isclass
from typing import Optional
import functools
import traceback
from dreamer.utils.logger import Logger


class CatchErrorInModule:
    """
    Decorator for methods of modules (or other classes) that logs any exception raised by the method instead of
    propagating it: the method then returns None, or, when ``fatal``, the program exits (in a Jupyter notebook, an
    exception is raised instead of exiting).
    """

    def __init__(self, with_trace: Optional[bool] = None, fatal: bool = False):
        """
        Stores the error-handling options.
        :param with_trace: Print also the error trace; None (default) reads ``sys_config.MODULE_ERROR_SHOW_TRACE`` when
            the error is caught.
        :param fatal: If True, exit (``exit(1)``) after logging; otherwise continue and return None.
        """
        self.with_trace = with_trace
        self.fatal = fatal

    def __call__(self, func):
        """
        Wraps ``func`` (a method; its first argument is the instance or class) with the error handling.
        :param func: The method to wrap.
        :return: The wrapped method.
        """
        @functools.wraps(func)
        def wrapper(mod, *args, **kwargs):
            """
            Calls the wrapped method and logs (with the module name and version) any exception it raises.
            :param mod: The instance (or class) the method is called on.
            :param args: Positional arguments of the method.
            :param kwargs: Keyword arguments of the method.
            :raises Exception: ``'Stopping...'`` when ``fatal`` and running inside IPython.
            :return: The method's result, or None after a non-fatal exception.
            """
            try:
                return func(mod, *args, **kwargs)
            except Exception as e:
                version = None
                if isinstance(mod, Module):
                    name = mod.name
                    version = mod.version
                else:
                    name = mod.__name__ if isclass(mod) else mod.__class__.__name__

                Logger(
                    f'In module {name} [version: {version}] caught {e.__class__.__name__}: {e}',
                    Logger.Levels.exception
                ).log()
                with_trace = self.with_trace
                if with_trace is None:
                    from dreamer.configs import sys_config
                    with_trace = sys_config.MODULE_ERROR_SHOW_TRACE
                if with_trace:
                    traceback.print_exc()
                if self.fatal:
                    try:
                        # This will throw an exception instead of exit if you are using a jupyter Notebook
                        __IPYTHON__
                        raise Exception('Stopping...')
                    except NameError:
                        exit(1)
        return wrapper


class Module(ABC):
    """
    The basic building block of the system: a named, versioned pipeline stage with an ``execute`` method.
    """

    def __init__(self,
                 name: Optional[str] = None,
                 description: Optional[str] = None,
                 version: Optional[str] = None):
        """
        Stores the module's identity.
        :param name: Module name (default: the class name)
        :param description: Description of the module
        :param version: The version of the module
        """
        self.name = name if name else self.__class__.__name__
        self.description = description
        self.version = version

    @abstractmethod
    def execute(self, *args, **kwargs):
        """
        Executes the module. The child classes specify the return value and arguments.
        :param args: Arguments defined by the child class.
        :param kwargs: Keyword arguments defined by the child class.
        """
        raise NotImplementedError
