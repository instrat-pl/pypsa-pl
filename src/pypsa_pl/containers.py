from enum import Enum, auto


class FileFormat(Enum):
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()

    CSV = auto()
    NC = auto()
