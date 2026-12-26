"""
java.py - CellProfiler-specific JVM utilities
"""

import logging
import os
import sys
from pathlib import Path

import scyjava

import cellprofiler_core.preferences

LOGGER = logging.getLogger(__name__)
BIOFORMATS_VERSION = "7.3.1"


def start_java():
    """Start CellProfiler's JVM via Javabridge

    JVM parameters are harvested from preferences and
    the environment variables:

    CP_JDWP_PORT - port # for debugging Java within the JVM
    cpprefs.get_awt_headless() - controls java.awt.headless to prevent
        awt from being invoked
    """
    if scyjava.jvm_started():
        return

    # java fetching
    # https://github.com/scijava/scyjava/issues/89
    if sys.platform in ("darwin", "win32") and getattr(sys, "frozen", False):
        jars = Path(sys._MEIPASS) / "java-jars"
        if not jars.is_dir():
            raise RuntimeError("The application bundle is missing its Java jars")
        scyjava.config.set_java_constraints(fetch="never")
        scyjava.config.add_classpath(str(jars / "*"))
    else:
        scyjava.config.set_java_constraints(fetch="auto", version="11")
        scyjava.config.endpoints.extend(
            f"ome:{artifact}:{BIOFORMATS_VERSION}"
            for artifact in ("formats-gpl", "formats-api", "formats-bsd")
        )
        scyjava.config.endpoints.append("org.scijava:scijava-config")

    LOGGER.info("Initializing Java Virtual Machine")
    args = [
        "-Dloci.bioformats.loaded=true",
    ]

    awt_headless = cellprofiler_core.preferences.get_awt_headless()
    if awt_headless:
        LOGGER.debug("JVM will be started with AWT in headless mode")
        args.append("-Djava.awt.headless=true")

    if "CP_JDWP_PORT" in os.environ:
        args.append(
            (
                "-agentlib:jdwp=transport=dt_socket,address=127.0.0.1:%s"
                ",server=y,suspend=n"
            )
            % os.environ["CP_JDWP_PORT"]
        )
    scyjava.start_jvm(options=args)
    configure_java_logging()
    #
    # Enable Bio-Formats directory cacheing
    #
    Location = scyjava.jimport("loci.common.Location")
    Location.cacheDirectoryListings(True)
    LOGGER.debug("Enabled Bio-formats directory cacheing")


def java_log_level(python_level):
    if python_level <= logging.DEBUG:
        return "DEBUG"
    if python_level <= logging.INFO:
        return "INFO"
    if python_level <= logging.WARNING:
        return "WARN"
    if python_level <= logging.CRITICAL:
        return "ERROR"
    return "OFF"


JAVA_LOGBACK_CONFIG = """<configuration>
  <appender name="stderr" class="ch.qos.logback.core.ConsoleAppender">
    <target>System.err</target>
    <encoder>
      <pattern>[bioformats - %level] %logger{{0}}: %m%n</pattern>
    </encoder>
  </appender>
  <root level="{level}">
    <appender-ref ref="stderr" />
  </root>
</configuration>
"""


def configure_java_logging():
    """Route Java (Bio-Formats) logging through a prefixed pattern at the third-party log level"""
    try:
        level = java_log_level(logging.root.getEffectiveLevel())
        context = scyjava.jimport("org.slf4j.LoggerFactory").getILoggerFactory()
        JoranConfigurator = scyjava.jimport(
            "ch.qos.logback.classic.joran.JoranConfigurator"
        )
        ByteArrayInputStream = scyjava.jimport("java.io.ByteArrayInputStream")
        configurator = JoranConfigurator()
        configurator.setContext(context)
        context.reset()
        config = JAVA_LOGBACK_CONFIG.format(level=level).encode("utf-8")
        configurator.doConfigure(ByteArrayInputStream(config))
    except Exception as e:
        LOGGER.debug(f"Could not configure Java logging: {e}")


def stop_java():
    LOGGER.info("Shutting down Java Virtual Machine")
    scyjava.shutdown_jvm()


def jimport(package):
    start_java()
    return scyjava.jimport(package)
