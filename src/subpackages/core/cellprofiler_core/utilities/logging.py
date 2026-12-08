import logging

CP_LOGGER_PREFIXES = ("cellprofiler", "cellprofiler_core", "cellprofiler_library")

LOGGING_DISABLED = logging.CRITICAL + 1

__third_party_logging = False


class SourceFormatter(logging.Formatter):
    """Prefix each record with its source: CP for CellProfiler, else the top-level package name"""

    def format(self, record):
        top_level = record.name.split(".")[0]
        record.source = "CP" if top_level in CP_LOGGER_PREFIXES else top_level
        return super().format(record)


def third_party_logging_enabled():
    return __third_party_logging


def get_cp_log_level():
    """The effective log level of CellProfiler's own loggers"""
    return logging.getLogger(CP_LOGGER_PREFIXES[0]).getEffectiveLevel()


__wx_log_target = None


def route_wx_logging():
    """Send wxWidgets' own log messages through Python logging under the "wx" logger

    Starting a wx.App deletes the active log target, so call this from wx.App.OnPreInit
    """
    global __wx_log_target

    import re
    import wx

    wx_logger = logging.getLogger("wx")
    level_label = re.compile(r"^(Error|Warning|Info|Debug|Trace): ")

    def python_level(wx_level):
        if wx_level <= wx.LOG_FatalError:
            return logging.CRITICAL
        if wx_level <= wx.LOG_Error:
            return logging.ERROR
        if wx_level <= wx.LOG_Warning:
            return logging.WARNING
        if wx_level <= wx.LOG_Info:
            return logging.INFO
        return logging.DEBUG

    class PythonLogTarget(wx.Log):
        def DoLogTextAtLevel(self, level, msg):
            py_level = python_level(level)
            if wx_logger.isEnabledFor(py_level):
                record = wx_logger.makeRecord(
                    wx_logger.name,
                    py_level,
                    "",
                    0,
                    level_label.sub("", msg),
                    (),
                    None,
                    func="wxLog",
                )
                wx_logger.handle(record)

    __wx_log_target = PythonLogTarget()
    __wx_log_target.SetTimestamp("")
    wx.Log.SetActiveTarget(__wx_log_target)


def set_log_level(log_level, subprocess=False, third_party=False):
    """Set the logging package's log level based on command-line options

    Unless third_party is True, logging from anything other than CellProfiler is disabled
    by raising the root logger above CRITICAL, which third-party loggers inherit
    """
    global __third_party_logging
    try:
        level = int(log_level) if log_level.isdigit() else log_level
        __third_party_logging = third_party

        if third_party:
            logging.root.setLevel(level)
            for name in CP_LOGGER_PREFIXES:
                logging.getLogger(name).setLevel(logging.NOTSET)
            # silence matplotlib debug messages, they're super annoying
            logging.getLogger("matplotlib").setLevel(logging.WARNING)
        else:
            for name in CP_LOGGER_PREFIXES:
                logging.getLogger(name).setLevel(level)
            logging.root.setLevel(LOGGING_DISABLED)

        if len(logging.root.handlers) == 0:
            stream_handler = logging.StreamHandler()
            if subprocess:
                fmt = logging.Formatter(
                    "%(process)d|%(levelno)s|%(name)s::%(funcName)s: %(message)s"
                )
            else:
                fmt = SourceFormatter(
                    "[%(source)s - %(levelname)s] %(name)s::%(funcName)s: %(message)s"
                )
            stream_handler.setFormatter(fmt)
            logging.root.addHandler(stream_handler)
    except ValueError as e:
        logging.config.fileConfig(log_level)
