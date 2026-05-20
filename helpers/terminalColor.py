import logging
from dataclasses import dataclass

# 1. Define Color Codes (Codes only, no text)
@dataclass
class Colors:
    info = '\033[93m'
    warn = '\033[38;5;214m'
    err = '\033[91m'
    success = '\033[92m'
    train = '\u001b[42;1m'
    reset = '\033[0m'

# 2. Define Custom Levels
SUCCESS_LEVEL = 25
TRAIN_LEVEL = 21
logging.addLevelName(SUCCESS_LEVEL, "SUCCESS")
logging.addLevelName(TRAIN_LEVEL, "TRAIN")
#Level      Value   Description
# CRITICAL  50     "Serious error, program may crash"
# ERROR     40     A specific function failed
# WARNING   30     Something unexpected happened
# SUCCESS   25     (Your custom level)
# TRAIN     21     (Your custom level)
# INFO      20     General confirmation that things are working
# DEBUG     10     Detailed info for diagnosing problems

class PartialColorFormatter(logging.Formatter):
    def __init__(self):
        super().__init__()
        # Map levels to specific color codes
        self.color_map = {
            logging.DEBUG:    Colors.info, # using info color for debug as fallback
            logging.INFO:     Colors.info,
            logging.WARNING:  Colors.warn,
            logging.ERROR:    Colors.err,
            logging.CRITICAL: Colors.err,
            SUCCESS_LEVEL:    Colors.success,
            TRAIN_LEVEL:      Colors.train,
        }

    def format(self, record):
        # 1. Get the color for this specific level
        color_code = self.color_map.get(record.levelno, Colors.reset)
        
        # 2. construct the format string
        # COLOR START -> [Time | Level] -> COLOR RESET -> [Message]
        
        # The syntax below colors ONLY the time and level
        log_fmt = (
            f"{color_code}[%(asctime)s | %(levelname)-8s]{Colors.reset} %(message)s"
        )
        
        formatter = logging.Formatter(log_fmt, datefmt="%H:%M:%S")
        return formatter.format(record)


def get_logger(name: str, verbosity: int = 1) -> logging.Logger:
    """ Creates and returns a logger with colored output based on verbosity level.

    Args:
        name (str): The name of the logger.
        verbosity (int, optional): Verbosity level for logging. Defaults to 1.
            - 0 = Only Warnings/Errors
            - 1 = Normal Info
            - 2 = Debug mode

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    
    # 1. Clear existing handlers to prevent duplicate logs if re-initialized
    if logger.hasHandlers():
        logger.handlers.clear()

    # 2. Determine Level based on verbosity input
    if verbosity == 0:
        logger.setLevel(logging.WARNING)
    elif verbosity == 1:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.DEBUG)

    # 3. Add Handler
    console = logging.StreamHandler()
    console.setFormatter(PartialColorFormatter()) # The class we defined earlier
    logger.addHandler(console)
        
    return logger

# Add custom methods so you can use logger.success()
logging.Logger.success = lambda self, msg, *args, **kwargs: self.log(SUCCESS_LEVEL, msg, *args, **kwargs)
logging.Logger.train = lambda self, msg, *args, **kwargs: self.log(TRAIN_LEVEL, msg, *args, **kwargs)