import logging

CP_LOGGER_PREFIXES = ("cellprofiler", "cellprofiler_core", "cellprofiler_library", "root")


class SourceFormatter(logging.Formatter):
    """Prefix each record with its source: CP for CellProfiler, else the top-level package name"""

    def format(self, record):
        top_level = record.name.split(".")[0]
        record.source = "CP" if top_level in CP_LOGGER_PREFIXES else top_level
        return super().format(record)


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
                    wx_logger.name, py_level, "", 0, level_label.sub("", msg), (), None, func="wxLog"
                )
                wx_logger.handle(record)

    __wx_log_target = PythonLogTarget()
    __wx_log_target.SetTimestamp("")
    wx.Log.SetActiveTarget(__wx_log_target)


def set_log_level(log_level, subprocess=False):
    """Set the logging package's log level based on command-line options"""
    try:
        if log_level.isdigit():
            logging.root.setLevel(int(log_level))
        else: # str, e.g. str(logging.INFO) -> '20' OR 'INFO'
            logging.root.setLevel(log_level)

        if len(logging.root.handlers) == 0:
            stream_handler = logging.StreamHandler()
            if subprocess:
                fmt = logging.Formatter("%(process)d|%(levelno)s|%(name)s::%(funcName)s: %(message)s")
            else:
                fmt = SourceFormatter("[%(source)s - %(levelname)s] %(name)s::%(funcName)s: %(message)s")
            stream_handler.setFormatter(fmt)
            logging.root.addHandler(stream_handler)

        # silence matplotlib debug messages, they're super annoying
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
    except ValueError as e:
        logging.config.fileConfig(log_level)
